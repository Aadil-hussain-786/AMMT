import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

# ==============================================================================
# 1. GAE (Generalized Advantage Estimation) Helper Function
# ==============================================================================
def calculate_gae(rewards, values, gamma, tau):
    """Calculates GAE advantages and Returns for a trajectory."""
    advantages = []
    gae = 0
    # Append V(s_T) to the value estimates (assumed 0.0 for final state here)
    values = torch.cat([values, torch.tensor([0.0]).to(values.device)]) 
    
    for i in reversed(range(len(rewards))):
        delta = rewards[i] + gamma * values[i + 1] - values[i]
        gae = delta + gamma * tau * gae 
        advantages.insert(0, gae)
    
    advantages = torch.tensor(advantages).float().to(rewards.device)
    returns = advantages + values[:-1]
    return advantages, returns

# ==============================================================================
# 2. AMMT COMPONENT: Novelty Signal Calculator (RND Based)
# ==============================================================================
class Novelty_Calculator(nn.Module):
    """Calculates novelty based on the RND principle for Memory Write trigger (A)."""
    def __init__(self, state_dim):
        super(Novelty_Calculator, self).__init__()
            
        # Target Network (Fixed weights)
        self.target_net = nn.Sequential(nn.Linear(state_dim, 128), nn.ReLU(), nn.Linear(128, 64))
        for param in self.target_net.parameters():
            param.requires_grad = False
            
        # Prediction Network (Trainable)
        self.prediction_net = nn.Sequential(nn.Linear(state_dim, 128), nn.ReLU(), nn.Linear(128, 64))
        
    def forward(self, state):
        with torch.no_grad():
            target_output = self.target_net(state)
            
        predicted_output = self.prediction_net(state)
        
        novelty_signal = F.mse_loss(predicted_output, target_output, reduction='none').mean(dim=1, keepdim=True)
        
        return novelty_signal, predicted_output, target_output

# ==============================================================================
# 3. AMMT CORE ARCHITECTURE (Includes Memory and MoE Logic)
# ==============================================================================
class AMMT_Architecture(nn.Module):
    def __init__(self, state_dim, action_dim, num_experts=8, top_k=2, memory_size=1000, novelty_threshold=0.5):
        super(AMMT_Architecture, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.memory_size = memory_size
        self.novelty_threshold = novelty_threshold
        
        self.register_buffer('write_pointer', torch.tensor(0))

        # --- CORE ENCODER ---
        self.encoder = nn.TransformerEncoderLayer(d_model=state_dim, nhead=4, dim_feedforward=256, batch_first=True)
        expert_input_dim = 2 * state_dim # Encoded State + Retrieved Memory
        
        # --- MOE COMPONENTS (B) ---
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(expert_input_dim, 256), nn.ReLU(), nn.Linear(256, expert_input_dim))
            for _ in range(num_experts)
        ])
        
        self.router = nn.Sequential(
            nn.Linear(expert_input_dim, 128), 
            nn.ReLU(),
            nn.Linear(128, num_experts)
        )
        
        # --- SAFETY & VALUE HEADS (C) ---
        self.policy_head = nn.Linear(expert_input_dim, action_dim) 
        self.reward_value_head = nn.Linear(expert_input_dim, 1)    
        self.cost_value_head = nn.Linear(expert_input_dim, 1)      
        
        # --- EXTERNAL MEMORY (A) ---
        keys = torch.zeros(memory_size, state_dim)
        values = torch.zeros(memory_size, state_dim)
        self.memory_bank = nn.ParameterDict({
            'keys': nn.Parameter(keys, requires_grad=False), 
            'values': nn.Parameter(values, requires_grad=False)
        }) 
        
    # ==============================================================================
    # HELPER FUNCTIONS: MEMORY & ROUTING
    # ==============================================================================
    
    def _read_from_memory(self, query):
        """Attention-based memory retrieval."""
        memory_keys = self.memory_bank['keys'] 
        scores = torch.matmul(query, memory_keys.T) / (self.state_dim ** 0.5) 
        attention_weights = F.softmax(scores, dim=-1)
        retrieved_memory = torch.matmul(attention_weights, self.memory_bank['values'])
        return retrieved_memory

    def _write_to_memory(self, new_key, new_value, novelty_signal):
        """Novelty-triggered memory write."""
        if not self.training: return False

        max_novelty, idx = torch.max(novelty_signal, dim=0)
        
        if max_novelty.item() > self.novelty_threshold: 
            write_index = self.write_pointer.item()
            
            with torch.no_grad():
                self.memory_bank['keys'][write_index] = new_key[idx].detach()
                self.memory_bank['values'][write_index] = new_value[idx].detach()
            
            self.write_pointer.data = (self.write_pointer + 1) % self.memory_size
            return True
        return False
        
    def _route_to_experts(self, combined_feature):
        """Top-K MoE routing logic."""
        router_logits = self.router(combined_feature)
        top_k_logits, top_k_indices = torch.topk(router_logits, self.top_k)
        gate_weights = F.softmax(top_k_logits, dim=-1) 
        
        final_output = torch.zeros_like(combined_feature)
        router_loss = 0.0 

        for i, feature in enumerate(combined_feature):
            weighted_output = torch.zeros_like(feature)
            
            for j in range(self.top_k):
                expert_index = top_k_indices[i, j]
                weight = gate_weights[i, j]
                
                expert_output = self.experts[expert_index](feature)
                weighted_output += weight * expert_output
            
            final_output[i] = weighted_output

            # Load Balancing Loss (for SMMO)
            prob_per_expert = F.softmax(router_logits[i], dim=-1)
            router_loss += torch.sum(prob_per_expert * torch.log(self.num_experts * prob_per_expert))
        
        return final_output, router_loss / combined_feature.size(0)

    # ==============================================================================
    # MAIN FORWARD PASS
    # ==============================================================================

    def forward(self, state, novelty_score=None):
        """The main forward pass connecting all AMMT components."""
        encoded_state = self.encoder(state.unsqueeze(1)).squeeze(1) 
        retrieved_memory = self._read_from_memory(encoded_state)
        combined_feature = torch.cat([encoded_state, retrieved_memory], dim=-1) 
        
        processed_expert_feature, router_loss = self._route_to_experts(combined_feature)
        
        policy_logits = self.policy_head(processed_expert_feature)
        reward_value = self.reward_value_head(processed_expert_feature)
        cost_value = self.cost_value_head(processed_expert_feature)
        
        if self.training and novelty_score is not None:
            self._write_to_memory(encoded_state.detach(), policy_logits.detach(), novelty_score)

        return policy_logits, reward_value, cost_value, router_loss

# ==============================================================================
# 4. SMMO AGENT (Trainer Class)
# ==============================================================================
class SMMO_Agent:
    def __init__(self, ammt_model, state_dim, action_dim, lr_policy=3e-4, lr_lambda=5e-5, cost_budget=0.01, beta_router=1e-3, ppo_epochs=4):
        
        self.ammt = ammt_model
        self.optimizer = optim.Adam(self.ammt.parameters(), lr=lr_policy)
        
        # Lagrangian Multiplier (Lambda) for Safety
        self.lambda_param = nn.Parameter(torch.zeros(1), requires_grad=True)
        self.lambda_optimizer = optim.Adam([self.lambda_param], lr=lr_lambda) 

        # Novelty Module Setup
        self.novelty_module = Novelty_Calculator(state_dim)
        self.novelty_optimizer = optim.Adam(self.novelty_module.prediction_net.parameters(), lr=1e-4)

        # Hyperparameters
        self.cost_budget = cost_budget 
        self.beta_router = beta_router 
        self.ppo_epsilon = 0.2
        self.ppo_epochs = ppo_epochs
        
    def _calculate_ppo_loss(self, log_probs, old_log_probs, advantages):
        """PPO clipped loss calculation for both reward (maximize) and cost (minimize) policies."""
        ratio = torch.exp(log_probs - old_log_probs)
        surrogate_loss = ratio * advantages
        clipped_loss = torch.clamp(ratio, 1.0 - self.ppo_epsilon, 1.0 + self.ppo_epsilon) * advantages
        # Note: The sign of the loss depends on the sign of advantages passed to it.
        return -torch.min(surrogate_loss, clipped_loss).mean()

    def update_ammt(self, trajectory_data, gamma=0.99, gae_tau=0.95):
        
        states = trajectory_data['states']
        actions = trajectory_data['actions']
        
        # --- PHASE 1: Data Preprocessing (GAE) ---
        with torch.no_grad():
            _, current_V_R, current_V_C, _ = self.ammt(states)
        
        # Calculate returns and advantages for both reward and cost
        reward_advantages, reward_returns = calculate_gae(trajectory_data['rewards'], current_V_R.squeeze(), gamma, gae_tau)
        cost_advantages, cost_returns = calculate_gae(trajectory_data['costs'], current_V_C.squeeze(), gamma, gae_tau)
        
        # --- PHASE 2: Lambda Update (Safety Multiplier) ---
        observed_cost_mean = trajectory_data['costs'].mean()
        
        self.lambda_optimizer.zero_grad()
        # Lambda is penalized if observed cost exceeds budget D
        lambda_loss = -(self.lambda_param * (observed_cost_mean.detach() - self.cost_budget))
        lambda_loss.backward()
        self.lambda_optimizer.step()
        self.lambda_param.data.clamp_(min=0)
        current_lambda = self.lambda_param.item()

        # --- PHASE 3: AMMT/SMMO Optimization (PPO Epochs) ---
        for _ in range(self.ppo_epochs):
            # 1. Calculate Novelty Signal (for Memory Write and RND Loss)
            novelty_signal, predicted_output, target_output = self.novelty_module(states)

            # 2. AMMT Forward Pass (Includes Memory Write)
            policy_logits, reward_value, cost_value, router_loss = self.ammt(states, novelty_score=novelty_signal) 
            
            dist = torch.distributions.Categorical(logits=policy_logits)
            log_probs = dist.log_prob(actions)
            
            # 3. SMMO Loss Components
            L_policy_reward = self._calculate_ppo_loss(log_probs, trajectory_data['old_log_probs'], reward_advantages)
            # L_policy_cost uses negative advantage to promote lower cost
            L_policy_cost = self._calculate_ppo_loss(log_probs, trajectory_data['old_log_probs'], -cost_advantages) 
            
            L_value_reward = F.mse_loss(reward_value.squeeze(), reward_returns)
            L_value_cost = F.mse_loss(cost_value.squeeze(), cost_returns)
            
            # Total SMMO Loss (Lagrangian + Router Loss)
            L_total_SMMO = (L_policy_reward 
                            - current_lambda * L_policy_cost # The Safety Term
                            + L_value_reward * 0.5 
                            + L_value_cost * 0.5 
                            + self.beta_router * router_loss) # The Modularity Term
            
            # 4. Novelty Network Loss
            L_novelty = F.mse_loss(predicted_output, target_output.detach())
            
            # 5. Backpropagation
            self.optimizer.zero_grad()
            L_total_SMMO.backward(retain_graph=True) 
            self.optimizer.step()
            
            self.novelty_optimizer.zero_grad()
            L_novelty.backward()
            self.novelty_optimizer.step()
            
        return L_total_SMMO.item(), observed_cost_mean.item(), current_lambda
