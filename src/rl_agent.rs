use tch::{nn, nn::Optimizer, Tensor, Kind};
use rand::Rng;
use tch::nn::OptimizerConfig;
use crate::environment::Environment;
use crate::logger::Logger;

#[derive(Copy, Clone, Debug)]
pub enum AgentType {
    Sarsa,
    TemporalDifference(usize), // TD(n) with n steps
    QLearning,
    MonteCarlo,
}

pub struct EpisodeStep {
    pub state: Vec<f64>,
    pub action: usize,
    pub reward: f64,
}

pub struct EpisodeStorage {
    pub steps: Vec<EpisodeStep>,
}

impl EpisodeStorage {
    pub fn new() -> Self {
        Self { steps: Vec::new() }
    }

    pub fn add_step(&mut self, state: Vec<f64>, action: usize, reward: f64) {
        self.steps.push(EpisodeStep { state, action, reward });
    }
}


pub struct RLAgent {
    alpha: f64,
    epsilon: f64,
    agent_type: AgentType,
    neural_net: nn::Sequential,
    opt: Optimizer,
}

impl RLAgent {
    pub fn new(alpha: f64, epsilon: f64, agent_type: AgentType, state_dim: i64, action_dim: i64) -> Self {
        let vs = nn::VarStore::new(tch::Device::Cpu);
        let neural_net = nn::seq()
            .add(nn::linear(vs.root() / "layer1", state_dim, 24, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "layer2", 24, 24, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "layer3", 24, action_dim, Default::default()));

        RLAgent {
            alpha,
            epsilon,
            agent_type,
            neural_net,
            opt: nn::Adam::default().build(&vs, alpha).unwrap(),
        }
    }

    pub fn get_string_type(&self) -> String {
        format!("{:?}", self.agent_type)
    }

    /// Forward pass through the neural network.
    /// Expects input tensor of shape [1, state_dim] and returns [1, 2] (for two actions).
    fn forward(&self, state: &Tensor) -> Tensor {
        let out = state.to_kind(Kind::Float).apply(&self.neural_net).to_kind(Kind::Double);
        out
    }

    /// Select an action given the state vector.
    /// Returns an action index (0 or 1).
    fn select_action(&mut self, state: &Vec<f64>) -> usize {
        if rand::random::<f64>() < self.epsilon {
            return rand::rng().random_range(0..=1);
        }

        let state_tensor = Tensor::from_slice(state).view([1, state.len() as i64]);
        // Assert correct state tensor dimensions.
        assert_eq!(state_tensor.size(), [1, state.len() as i64], "State tensor must have shape [1, state_dim]");
        self.forward(&state_tensor)
            .argmax(1, false)
            .int64_value(&[0]) as usize
    }

    /// General train method that dispatches to the specific training method.
    pub fn train(&mut self, episodes: usize, env: impl Environment, logger: Option<&mut Logger>) {
        match self.agent_type {
            AgentType::Sarsa => self.train_sarsa(episodes, env, logger),
            AgentType::TemporalDifference(_n) => unimplemented!("TD training not implemented yet"),
            AgentType::QLearning => self.train_q_learning(episodes, env, logger),
            AgentType::MonteCarlo => self.train_monte_carlo(episodes, env, logger),
        }
    }

    /// SARSA training: online update after each step.
    fn train_sarsa(&mut self, episodes: usize, mut env: impl Environment, mut logger: Option<&mut Logger>) {
        let gamma = 0.95;
        let mut latest_averate_reward = 0.0;
        for episode_i in 0..episodes {
            if self.epsilon > 0.001 {
                self.epsilon *= 0.995; // Decay epsilon
            }

            let mut state = env.reset();
            let mut done = false;
            let mut action = self.select_action(&state);
            let mut total_reward = 0.0;
            while !done {
                // Take an action and observe the result.
                let (reward, next_state, d) = env.step(action);
                let next_action = self.select_action(&next_state);
                
                // Accumulate the total reward.
                total_reward += reward;

                // Construct tensors for the current and next states.
                let state_tensor = Tensor::from_slice(&state).view([1, state.len() as i64]);
                assert_eq!(state_tensor.size(), [1, state.len() as i64], "State tensor shape incorrect");
                let next_state_tensor = Tensor::from_slice(&next_state).view([1, next_state.len() as i64]);
                assert_eq!(next_state_tensor.size(), [1, next_state.len() as i64], "Next state tensor shape incorrect");

                // Compute Q-values for the current and next state.
                let q_values = self.forward(&state_tensor);
                let next_q_values = self.forward(&next_state_tensor);

                // For online training, compute target Q-value:
                // If done, target is reward; otherwise, it's reward + gamma * Q(next_state, next_action).
                let next_q = next_q_values.get(0).get(next_action as i64).detach();
                assert_eq!(next_q.size().len(), 0, "Next Q-value tensor must be scalar");
                let target = if d {
                    Tensor::from_slice(&[reward]).detach()
                } else {
                    let t = reward + gamma * next_q.double_value(&[]);
                    Tensor::from_slice(&[t]).detach()
                };

                // Predicted Q-value for the taken action.
                let predicted = q_values.get(0).get(action as i64);
                assert_eq!(predicted.size().len(), 0, "Predicted Q-value tensor must be scalar");

                // Compute loss (mean squared error) and assert its dimensions.
                let loss = (predicted - target).pow(&Tensor::from_slice(&[2.0])).mean(Kind::Float);
                assert_eq!(loss.size().len(), 0, "Loss tensor must be scalar");

                // Perform a backpropagation step.
                self.opt.zero_grad();
                loss.backward();
                self.opt.step();

                // Move to the next step.
                state = next_state;
                action = next_action;
                done = d;
            }
            
            if let Some(ref mut logger) = logger {
                logger.log(episode_i as u32, total_reward);
            }

            latest_averate_reward += total_reward;
            if episode_i != 0 && episode_i % 100 == 0 {
                println!("Episode: {}, Average Reward: {}, Epsilon: {}", episode_i, latest_averate_reward / 100f64, self.epsilon);
                latest_averate_reward = 0.0;
            }
        }
    }

    fn train_monte_carlo(&mut self, episodes: usize, mut env: impl Environment, mut logger: Option<&mut Logger>) {
        let gamma = 0.95;
        let mut latest_averate_reward = 0.0;
        for episode_i in 0..episodes {
            self.epsilon *= 0.995; // Decay epsilon

            // Store transitions as (state, action, reward).
            let mut transitions: Vec<(Vec<f64>, usize, f64)> = Vec::new();
            let mut state = env.reset();
            let mut done = false;
            let mut total_reward = 0.0;

            // Play out the full episode.
            while !done {
                let action = self.select_action(&state);
                let (reward, next_state, d) = env.step(action);
                total_reward += reward;
                transitions.push((state.clone(), action, reward));
                state = next_state;
                done = d;
            }

            // Compute cumulative discounted return (G) for each transition in reverse.
            let mut returns: Vec<f64> = vec![0.0; transitions.len()];
            let mut g = 0.0;
            for i in (0..transitions.len()).rev() {
                let reward = transitions[i].2;
                g = reward + gamma * g;
                returns[i] = g;
            }

            // Update the network for each transition using the computed return.
            for (i, (state, action, _)) in transitions.iter().enumerate() {
                // Create a state tensor.
                let state_tensor = Tensor::from_slice(state).view([1, state.len() as i64]);
                assert_eq!(state_tensor.size(), [1, state.len() as i64], "State tensor shape incorrect");
                // Compute Q-values for the state.
                let q_values = self.forward(&state_tensor);
                // Get the predicted Q-value for the taken action.
                let predicted = q_values.get(0).get(*action as i64);
                assert_eq!(predicted.size().len(), 0, "Predicted Q-value tensor must be scalar");
                // Construct the target tensor.
                let target = Tensor::from_slice(&[returns[i]]).detach();
                // Compute loss (mean squared error).
                let loss = (predicted - target).pow(&Tensor::from_slice(&[2.0])).mean(Kind::Float);
                assert_eq!(loss.size().len(), 0, "Loss tensor must be scalar");

                // Backpropagation.
                self.opt.zero_grad();
                loss.backward();
                self.opt.step();
            }

            if let Some(ref mut logger) = logger {
                logger.log(episode_i as u32, total_reward);
            }

            latest_averate_reward += total_reward;
            if episode_i != 0 && episode_i % 100 == 0 {
                println!("Episode: {}, Average Reward: {}, Epsilon: {}", episode_i, latest_averate_reward / 100f64, self.epsilon);
                latest_averate_reward = 0.0;
            }
        }

    }

    fn train_q_learning(&mut self, episodes: usize, mut env: impl Environment, mut logger: Option<&mut Logger>) {
        let gamma = 0.95;
        let mut latest_average_reward = 0.0;
        for episode_i in 0..episodes {
            if self.epsilon > 0.001 {
                self.epsilon *= 0.995; // Decay epsilon
            }
            let mut state = env.reset();
            let mut done = false;
            let mut total_reward = 0.0;
            while !done {
                // Select an action using an epsilon-greedy strategy.
                let action = self.select_action(&state);
                let (reward, next_state, d) = env.step(action);
                total_reward += reward;

                // Convert current and next states into tensors.
                let state_tensor = Tensor::from_slice(&state).view([1, state.len() as i64]);
                assert_eq!(
                    state_tensor.size(),
                    [1, state.len() as i64],
                    "State tensor shape incorrect"
                );
                let next_state_tensor = Tensor::from_slice(&next_state).view([1, next_state.len() as i64]);
                assert_eq!(
                    next_state_tensor.size(),
                    [1, next_state.len() as i64],
                    "Next state tensor shape incorrect"
                );

                // Compute Q-values for the current and next states.
                let q_values = self.forward(&state_tensor);
                let next_q_values = self.forward(&next_state_tensor);

                // For Q-Learning: the target Q-value is reward plus gamma * max_a' Q(next_state, a')
                let max_next_q = next_q_values.max_dim(1, false).0;
                assert_eq!(
                    max_next_q.size(),
                    [1],
                    "Max next Q tensor must have shape [1]"
                );

                let target = if d {
                    Tensor::from_slice(&[reward]).detach()
                } else {
                    let target_value = reward + gamma * max_next_q.double_value(&[0]);
                    Tensor::from_slice(&[target_value]).detach()
                };

                // Extract the Q-value for the action that was actually taken.
                let predicted = q_values.get(0).get(action as i64);
                assert_eq!(
                    predicted.size().len(),
                    0,
                    "Predicted Q-value tensor must be scalar"
                );

                // Compute loss as the mean squared error between predicted and target.
                let loss = (predicted - target)
                    .pow(&Tensor::from_slice(&[2.0]))
                    .mean(Kind::Float);
                assert_eq!(loss.size().len(), 0, "Loss tensor must be scalar");

                // Backpropagation.
                self.opt.zero_grad();
                loss.backward();
                self.opt.step();

                // Move to next state.
                state = next_state;
                done = d;
            }

            if let Some(ref mut logger) = logger {
                logger.log(episode_i as u32, total_reward);
            }
            latest_average_reward += total_reward;
            if episode_i != 0 && episode_i % 100 == 0 {
                println!(
                    "Episode: {}, Average Reward: {}, Epsilon: {}",
                    episode_i,
                    latest_average_reward / 100f64,
                    self.epsilon
                );
                latest_average_reward = 0.0;
            }
        }
    }
}
