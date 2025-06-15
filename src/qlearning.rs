use rand::Rng;
use tch::{nn, Kind, Tensor};
use tch::nn::OptimizerConfig;
use crate::agent::Agent;
use crate::environment::Environment;
use crate::logger::Logger;

#[derive(Debug)]
pub enum AgentType{
    Sarsa,
    QLearning,
}

pub struct QLearningAgent {
    epsilon_soft: f64,
    
    nn : nn::Sequential,
    opt: nn::Optimizer,
    
    env: Box<dyn Environment>,
    agent_type: AgentType,
}

impl QLearningAgent {
    pub fn new(agent_type: AgentType, env: Box<dyn Environment>) -> Self {
        let vs = nn::VarStore::new(tch::Device::Cpu);
        let nn = nn::seq()
            .add(nn::linear(vs.root() / "layer1", env.state_dim() as i64, 24, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "layer2", 24, 4, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "layer3", 4, env.action_dim() as i64, Default::default()));

        QLearningAgent {
            epsilon_soft : 0.6,
            nn,
            opt: nn::Adam::default().build(&vs, 0.001).unwrap(),
            env,
            agent_type,
        }
    }

    pub fn get_string_type(&self) -> String {
        format!("{:?}", self.agent_type)
    }

    fn forward(&self, state: &Tensor) -> Tensor {
        let out = state.to_kind(Kind::Float).apply(&self.nn).to_kind(Kind::Double);
        out
    }

    fn select_action(&mut self, state: &Vec<f64>) -> usize {
        if rand::random::<f64>() < self.epsilon_soft {
            return rand::rng().random_range(0..=1);
        }

        let state_tensor = Tensor::from_slice(state).view([1, state.len() as i64]);
        assert_eq!(state_tensor.size(), [1, state.len() as i64], "State tensor must have shape [1, state_dim]");
        self.forward(&state_tensor)
            .argmax(1, false)
            .int64_value(&[0]) as usize
    }
    
    
    pub fn train(&mut self, episodes: usize, mut logger: Option<&mut Logger>) {
        let gamma_discount = 0.99;
        // let gamma_discount = 1.;
        let mut latest_averate_reward = 0.0;
        
        for episode_i in 0..episodes {
            if self.epsilon_soft > 0.01 {
                // Decay epsilon
                self.epsilon_soft *= 0.999;
            }
            
            if episode_i > episodes / 2 {
                self.epsilon_soft = 0.00;
            }

            let mut state = self.env.reset();
            let mut done = false;
            let mut action = self.select_action(&state);
            let mut total_reward = 0.0;
            while !done {
                // Take an action and observe the result.
                let (reward, next_state, d) = self.env.step(action);
                let next_action = self.select_action(&next_state);

                // Accumulate the total reward.
                total_reward += reward;

                // Construct tensors for the current and next states.
                let state_tensor = Tensor::from_slice(&state).view([1, state.len() as i64]);
                assert_eq!(state_tensor.size(), [1, state.len() as i64], "State tensor shape incorrect");
                let next_state_tensor = Tensor::from_slice(&next_state).view([1, next_state.len() as i64]);
                assert_eq!(next_state_tensor.size(), [1, next_state.len() as i64], "Next state tensor shape incorrect");

                // Compute Q-values
                let q_values = self.forward(&state_tensor);

                // Compute target Q-value
                let target = match self.agent_type {
                    AgentType::Sarsa => {
                        if d {
                            Tensor::from(reward)
                        } else {
                            reward + gamma_discount * self.forward(&next_state_tensor).detach().get(0).get(next_action as i64)
                        }
                    },
                    AgentType::QLearning => {
                        if d {
                            Tensor::from(reward)
                        } else {
                            // println!("--------------------");
                            // 
                            // println!("{:?}", self.forward(&next_state_tensor));
                            // println!("{:?}", self.forward(&next_state_tensor).max_dim(1, false));
                            // println!("{:?}", self.forward(&next_state_tensor).max_dim(1, false).0);
                            // 
                            // println!("----------");
                            // 
                            // println!("{:?}", self.forward(&next_state_tensor).detach().get(0));
                            // println!("{:?}", self.forward(&next_state_tensor).detach().get(0).get(next_action as i64));
                            // 
                            // println!("--------------------");

                            reward + gamma_discount * self.forward(&next_state_tensor).max_dim(1, false).0.detach()
                        }
                    }
                };
                // Get the predicted Q-value
                let q_value = q_values.get(0).get(action as i64);

                // Compute the loss
                let loss = (q_value - target.detach()).square();
                // Print the loss for debugging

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
            const PRINT_INTERVAL: usize = 52;
            if episode_i != 0 && episode_i % PRINT_INTERVAL == 1 {
                println!("Episode: {}, Average Reward: {}, Epsilon: {}", episode_i, latest_averate_reward / PRINT_INTERVAL as f64, self.epsilon_soft);
                latest_averate_reward = 0.0;
            }
        }
    }
    
    pub fn benchmark(&mut self, mut env: Box<dyn Environment>) -> f64 {
        let mut state = env.reset();
        let mut done = false;
        let mut action = self.select_action(&state);
        let mut total_reward = 0.0;
        while !done {
            // Take an action and observe the result.
            let (reward, next_state, d) = env.step(action);
            total_reward += reward;
            state = next_state;
            action = self.select_action(&state);
            done = d;
        }
        
        total_reward
    }
}

impl Agent for QLearningAgent {
    fn get_string_type(&self) -> String {
        self.get_string_type()
    }

    fn train(&mut self, episodes: usize, logger: Option<&mut Logger>) {
        self.train(episodes, logger);
    }

    fn benchmark(&mut self, env: Box<dyn Environment>) -> f64 {
        self.benchmark(env)
    }
}
