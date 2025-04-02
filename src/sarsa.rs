use gym_rs::utils::renderer::RenderMode;
use tch::{nn, Kind, Tensor};
use rand::{rng, Rng};
use tch::nn::{Module, OptimizerConfig};
use crate::cartpole::CartPole;
use crate::logger::Logger;

pub struct SarsaAgent {
    alpha: f64, // learning rate
    epsilon: f64, // exploration rate
    neural_net: nn::Sequential,
    opt: nn::Optimizer,
}

impl SarsaAgent {
    pub fn new(alpha: f64, epsilon: f64) -> Self {
        let vs = nn::VarStore::new(tch::Device::Cpu);
        let neural_net = nn::seq()
            .add(nn::linear(vs.root() / "layer1", 4, 24, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "layer2", 24, 24, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "layer3", 24, 2, Default::default()));

        SarsaAgent {
            alpha,
            epsilon,
            neural_net,
            opt: nn::Adam::default().build(&vs, alpha).unwrap(),
        }
    }

    fn forward(&self, state: &Tensor) -> Tensor {
        // convert to Kind::Float
        let state = state.to_kind(Kind::Float);
        // forward pass
        let q_values = self.neural_net.forward(&state);
        // convert to Kind::Double
        q_values.to_kind(Kind::Double)

    }

    fn select_action(&mut self, state: &Vec<f64>) -> usize {
        if rand::random::<f64>() < self.epsilon {
            return rng().random_range(0..=1);
        }

        // Use the neural network to predict the Q-values
        let state_tensor = Tensor::from_slice(state).view([1, state.len() as i64]);

        let q_values = self.forward(&state_tensor);

        // Select the action with the highest Q-value
        q_values.argmax(1, false).int64_value(&[0]) as usize
    }

    fn update(&mut self, state: &Vec<f64>, action: usize, reward: f64, next_state: &Vec<f64>, done: bool) {
        // Convert states to tensors
        let state_tensor = Tensor::from_slice(state).view([1, state.len() as i64]);
        let next_state_tensor = Tensor::from_slice(next_state).view([1, next_state.len() as i64]);

        // Get the Q-values for the current and next states
        let q_values = self.forward(&state_tensor);
        let next_q_values = self.forward(&next_state_tensor);

        // Compute target Q-value
        let target = if done {
            Tensor::from(reward)
        } else {
            reward + 0.95 * next_q_values.max_dim(1, false).0.detach()
        };

        // Get predicted Q-value
        let q_value = q_values.get(0).get(action as i64);

        // Compute loss
        let loss = (q_value - target).pow(&Tensor::from(2.0)).mean(Kind::Float);

        // Backpropagation step
        self.opt.zero_grad();
        loss.backward();
        self.opt.step();

        // Debugging output
        // println!("Loss: {}", loss.double_value(&[]));
    }

    pub fn train(&mut self, episodes: usize, mut env: CartPole, mut logger: Option<&mut Logger>) {
        let mut latest_averate_reward = 0.0;

        for episode in 0..episodes {
            
            self.epsilon = self.epsilon * 0.994;
            
            let mut state = env.reset();
            let mut done = false;
            let mut total_reward = 0.0;

            if episode != 0 && episode % 100 == 0 {
                println!("Episode: {}, Average Reward: {}", episode, latest_averate_reward / 100f64);
                latest_averate_reward = 0.0;
            }

            while !done {
                let action = self.select_action(&state);
                let (reward, next_state, d) = env.step(action);
                done = d;

                self.update(&state, action, reward, &next_state, done);

                state = next_state;
                total_reward += reward;
            }
            
            if let Some(ref mut logger) = logger {
                logger.log(episode as u32, total_reward);
            }

            latest_averate_reward += total_reward;
        }
    }


}
