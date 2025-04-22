use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::{Rc, Weak};
use rand::prelude::*;
use tch::{nn, Tensor, Kind, Device};
use tch::nn::{ModuleT, OptimizerConfig};
use crate::environment::Environment;
use crate::logger::Logger;

const MAX_MCTS_ITERS: usize = 100;
const DISCOUNT: f64 = 0.99;

pub struct MuZeroNode {
    latent_state: Tensor,
    parent: Option<Weak<RefCell<MuZeroNode>>>,
    children: HashMap<usize, Rc<RefCell<MuZeroNode>>>,
    visit_count: usize,
    total_value: f64,
    reward: f64,
    action: usize,
    is_terminal: bool,
    action_dim: usize,
}

impl MuZeroNode {
    pub fn new(latent_state: Tensor, reward: f64, action: usize, is_terminal: bool,
               parent: Option<Weak<RefCell<MuZeroNode>>>, action_dim: usize) -> Rc<RefCell<Self>> {
        Rc::new(RefCell::new(MuZeroNode {
            latent_state,
            parent,
            children: HashMap::new(),
            visit_count: 0,
            total_value: 0.0,
            reward,
            action,
            is_terminal,
            action_dim,
        }))
    }

    fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    fn ucb_score(&self, parent_visits: usize) -> f64 {
        if self.visit_count == 0 {
            return f64::INFINITY;
        }
        let q = self.total_value / self.visit_count as f64;
        let u = (parent_visits as f64).ln().sqrt() / (1 + self.visit_count) as f64;
        q + 1.0 * u
    }

    fn best_child(&self) -> Rc<RefCell<MuZeroNode>> {
        self.children.values()
            .max_by(|a, b| a.borrow().ucb_score(self.visit_count)
                .partial_cmp(&b.borrow().ucb_score(self.visit_count)).unwrap())
            .unwrap()
            .clone()
    }

    fn select(node: Rc<RefCell<MuZeroNode>>) -> Rc<RefCell<MuZeroNode>> {
        let mut current = node;
        loop {
            let is_leaf = current.borrow().is_leaf() || current.borrow().is_terminal;
            if is_leaf {
                return current;
            }
            let next = current.borrow().best_child();
            current = next;
        }
    }

    fn expand(node: Rc<RefCell<MuZeroNode>>, action: usize,
              dynamics_net: &nn::Sequential, reward_head: &nn::Sequential,
              value_head: &nn::Sequential) -> Rc<RefCell<MuZeroNode>> {

        let parent_latent = node.borrow().latent_state.shallow_clone();
        let action_tensor = Tensor::from(action as i64).unsqueeze(0).to_kind(Kind::Float);
        let input = Tensor::cat(&[parent_latent, action_tensor], 1);

        let next_latent = input.apply(dynamics_net);
        let reward = input.apply(reward_head).double_value(&[0]);

        // Simulated "is_terminal" flag: always false for simplicity, extend as needed
        let child = MuZeroNode::new(
            next_latent, reward, action, false, Some(Rc::downgrade(&node)), node.borrow().action_dim);
        node.borrow_mut().children.insert(action, child.clone());
        child
    }

    fn simulate(&self, value_head: &nn::Sequential) -> f64 {
        self.latent_state.apply(value_head).double_value(&[0])
    }

    fn backpropagate(&mut self, value: f64) {
        self.visit_count += 1;
        self.total_value += self.reward + DISCOUNT * value;

        if let Some(parent) = self.parent.as_ref().and_then(|p| p.upgrade()) {
            parent.borrow_mut().backpropagate(self.reward + DISCOUNT * value);
        }
    }

    fn mcts_policy(
        root_latent: Tensor,
        action_dim: usize,
        dynamics_net: &nn::Sequential,
        reward_head: &nn::Sequential,
        value_head: &nn::Sequential,
    ) -> usize {
        let root = MuZeroNode::new(root_latent, 0.0, 0, false, None, action_dim);

        for _ in 0..MAX_MCTS_ITERS {
            let selected = MuZeroNode::select(Rc::clone(&root));
            let actions = (0..action_dim).collect::<Vec<_>>();
            let action = *actions.choose(&mut rand::thread_rng()).unwrap();

            let expanded = MuZeroNode::expand(selected, action, dynamics_net, reward_head, value_head);
            let value = expanded.borrow().simulate(value_head);
            expanded.borrow_mut().backpropagate(value);
        }

        root.borrow().children.iter()
            .max_by_key(|(_, child)| child.borrow().visit_count)
            .map(|(action, _)| *action)
            .unwrap()
    }
}

pub struct MuZeroAgent {
    epsilon_soft: f64,
    action_dim: usize,
    env: Box<dyn Environment>,
    vs: nn::VarStore,
    representation_net: nn::Sequential,
    dynamics_net: nn::Sequential,
    reward_head: nn::Sequential,
    value_head: nn::Sequential,
    opt: nn::Optimizer,
}

impl MuZeroAgent {
    pub fn new(env: Box<dyn Environment>) -> Self {
        let vs = nn::VarStore::new(Device::Cpu);
        let root = &vs.root();
        let obs_dim = env.state_dim();
        let latent_dim = 24;
        let action_dim = env.action_dim();

        let representation_net = nn::seq()
            .add(nn::linear(root / "repr1", obs_dim as i64, 32, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(root / "repr2", 32, latent_dim, Default::default()));

        let dynamics_net = nn::seq()
            .add(nn::linear(root / "dyn1", latent_dim + 1, 32, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(root / "dyn2", 32, latent_dim, Default::default()));

        let reward_head = nn::seq()
            .add(nn::linear(root / "r1", latent_dim + 1, 16, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(root / "r2", 16, 1, Default::default()));

        let value_head = nn::seq()
            .add(nn::linear(root / "v1", latent_dim, 16, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(root / "v2", 16, 1, Default::default()));

        let opt = nn::Adam::default().build(&vs, 0.001).unwrap();

        MuZeroAgent {
            epsilon_soft: 0.3,
            env,
            action_dim,
            vs,
            representation_net,
            dynamics_net,
            reward_head,
            value_head,
            opt,
        }
    }

    pub fn train(&mut self, episodes: usize, mut logger: Option<&mut Logger>) {
        let mut latest_averate_reward = 0.0;
        
        for episode_i in 0..episodes {
            if self.epsilon_soft > 0.01 {
                self.epsilon_soft *= 0.995;
            }

            let mut state = self.env.reset();
            let mut done = false;
            let mut total_reward = 0.0;

            while !done {
                let obs_tensor = Tensor::from_slice(&state).view([1, state.len() as i64]).to_kind(Kind::Float);
                let latent = obs_tensor.apply(&self.representation_net);

                let action = if rand::random::<f64>() < self.epsilon_soft {
                    rand::rng().random_range(0..self.action_dim)
                } else {
                    MuZeroNode::mcts_policy(
                        latent.shallow_clone(),
                        self.action_dim,
                        &self.dynamics_net,
                        &self.reward_head,
                        &self.value_head)
                };

                let (reward, next_state, d) = self.env.step(action);
                total_reward += reward;
                done = d;

                let next_obs_tensor = Tensor::from_slice(&next_state).view([1, next_state.len() as i64]).to_kind(Kind::Float);
                let next_latent = next_obs_tensor.apply(&self.representation_net);
                let pred_latent = Tensor::cat(&[latent.shallow_clone(), Tensor::from(action as i64).unsqueeze(0).to_kind(Kind::Float)], 1)
                    .apply(&self.dynamics_net);

                let pred_reward = Tensor::cat(&[latent.shallow_clone(), Tensor::from(action as i64).unsqueeze(0).to_kind(Kind::Float)], 1)
                    .apply(&self.reward_head);

                let target_reward = Tensor::from(reward).to_kind(Kind::Float);
                let target_value = if done {
                    Tensor::from(reward)
                } else {
                    Tensor::from(reward) + DISCOUNT * next_latent.apply(&self.value_head)
                };

                let pred_value = latent.apply(&self.value_head);
                let value_loss = (pred_value - target_value.detach()).square().mean(Kind::Float);
                let reward_loss = (pred_reward - target_reward.unsqueeze(0)).square().mean(Kind::Float);
                let transition_loss = (pred_latent - next_latent.detach()).square().mean(Kind::Float);

                let loss = value_loss + reward_loss + transition_loss;

                self.opt.zero_grad();
                loss.backward();
                self.opt.step();

                state = next_state;
            }

            if let Some(ref mut logger) = logger {
                logger.log(episode_i as u32, total_reward);
            }

            latest_averate_reward += total_reward;
            const PRINT_INTERVAL: usize = 4;
            if episode_i != 0 && episode_i % PRINT_INTERVAL == 1 {
                println!("Episode: {}, Average Reward: {}, Epsilon: {}", episode_i, latest_averate_reward / PRINT_INTERVAL as f64, self.epsilon_soft);
                latest_averate_reward = 0.0;
            }
        }
    }

    pub fn benchmark(&mut self, mut env: Box<dyn Environment>) -> f64 {
        let mut state = env.reset();
        let mut total_reward = 0.0;
        let mut done = false;

        while !done {
            let obs_tensor = Tensor::from_slice(&state).view([1, state.len() as i64]).to_kind(Kind::Float);
            let latent = obs_tensor.apply(&self.representation_net);
            let action = MuZeroNode::mcts_policy(
                latent.shallow_clone(),
                self.action_dim,
                &self.dynamics_net,
                &self.reward_head,
                &self.value_head);
            let (reward, next_state, d) = env.step(action);
            total_reward += reward;
            state = next_state;
            done = d;
        }

        total_reward
    }

    pub fn get_string_type(&self) -> String {
        "MuZero".to_string()
    }
}
