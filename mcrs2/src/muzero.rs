// muzero.rs

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts;
use std::rc::{Rc, Weak};
use rand::prelude::*;
use rand::Rng;
use tch::{nn, Tensor, Kind, Device};
use tch::nn::{Module, OptimizerConfig};
use crate::agent::Agent;
use crate::environment::Environment;
use crate::logger::Logger;
use crate::qlearning::QLearningAgent;

const MAX_ITERATIONS: usize = 10;
const EXPLORATION_CONSTANT: f64 = 1.0 / consts::SQRT_2;

pub struct MuZeroNode {
    state: Vec<f64>,
    children: HashMap<usize, Rc<RefCell<MuZeroNode>>>,
    parent: Option<Weak<RefCell<MuZeroNode>>>,
    visit_count: usize,
    reward: f64,
    total_reward: f64,
    action: usize,
    terminal_state: bool,
    action_dim: usize,
    state_dim: usize,
}

impl MuZeroNode {
    pub fn new(state: Vec<f64>, terminal_state: bool, reward: f64, action: usize, parent: Option<Weak<RefCell<MuZeroNode>>>, action_dim: usize, state_dim: usize) -> Rc<RefCell<MuZeroNode>> {
        Rc::new(RefCell::new(MuZeroNode {
            state,
            action_dim,
            state_dim,
            children: HashMap::new(),
            parent,
            visit_count: 0,
            reward,
            total_reward: 0f64,
            action,
            terminal_state,
        }))
    }

    fn is_expandable(&self) -> bool {
        self.children.len() < self.action_dim
    }

    fn expandable_actions(&self) -> Vec<usize> {
        let mut actions = (0..self.action_dim).collect::<Vec<_>>();
        for action in self.children.keys() {
            actions.retain(|x| x != action);
        }
        actions
    }

    fn ucb_score(&self, parent_visit_count: usize) -> f64 {
        if self.visit_count == 0 {
            return f64::INFINITY;
        }
        let exploitation = self.total_reward / self.visit_count as f64;
        let  exploration = (parent_visit_count as f64).ln() / (self.visit_count as f64);

        exploitation + EXPLORATION_CONSTANT * exploration.sqrt()
    }

    fn get_best_child(&self) -> Rc<RefCell<MuZeroNode>> {
        let mut best_score = f64::NEG_INFINITY;
        let mut best_child: Option<Rc<RefCell<MuZeroNode>>> = None;

        for child in self.children.values() {
            let score = child.borrow().ucb_score(self.visit_count);
            if score > best_score {
                best_score = score;
                best_child = Some(Rc::clone(child));
            }
        }

        best_child.unwrap()
    }

    fn selection(node: Rc<RefCell<MuZeroNode>>) -> Rc<RefCell<MuZeroNode>> {
        if node.borrow().is_expandable() || node.borrow().terminal_state {
            return node;
        }
        let next = node.borrow().get_best_child();

        Self::selection(next)
    }

    fn expansion(node: Rc<RefCell<MuZeroNode>>, env: &dyn Environment, reward_net: &nn::Sequential) -> Rc<RefCell<MuZeroNode>> {
        assert!(node.borrow().is_expandable());
        assert!(!node.borrow().terminal_state);

        let new_action = *node.borrow().expandable_actions().choose(&mut rand::rng()).unwrap();
        // let mut new_state = node.borrow().state.clone();

        // let (reward, done) = new_state.step(new_action);
        let (_, new_state, done) = env.simulate_step(node.borrow().state.clone(), new_action);

        // let state_tensor = Tensor::from_slice(&node.borrow().state).view([1, node.borrow().state_dim as i64]);
        // let action_tensor = Tensor::from_slice(&[new_action as f64]).view([1, 1]);
        // let cat_tensor = Tensor::cat(&[state_tensor, action_tensor], 1).to_kind(Kind::Float);
        // 
        // let reward = reward_net.forward(&cat_tensor).double_value(&[0]);
        let reward = MuZeroAgent::forward_reward_head(&node.borrow().state, new_action, reward_net).double_value(&[0]);
        
        let new_child = MuZeroNode::new(
            new_state,
            done,
            reward,
            new_action,
            Some(Rc::downgrade(&node)),
            env.action_dim(),
            env.state_dim());

        let old_val = node.borrow_mut().children.insert(new_action, new_child);

        assert!(old_val.is_none());

        Rc::clone(node.borrow().children.get(&new_action).unwrap())
    }

    fn simulation(&mut self, state_value_nn: &nn::Sequential) -> f64 {
        let mut state = self.state.clone();

        let state_tensor = Tensor::from_slice(&state).view([1, state.len() as i64]);
        assert_eq!(state_tensor.size(), [1, state.len() as i64], "State tensor must have shape [1, state_dim]");
        let out = state_tensor.to_kind(tch::Kind::Float).apply(state_value_nn).to_kind(tch::Kind::Double);
        assert_eq!(out.size(), [1, 1], "Output tensor must have shape [1, 1]");

        out.double_value(&[0])
    }

    fn backpropagation(&mut self, reward: f64) {
        self.visit_count += 1;
        self.total_reward += self.reward + reward;

        if let Some(parent) = self.parent.as_ref() {
            let parent = parent.upgrade().unwrap();

            parent.borrow_mut().backpropagation( self.reward + reward);
        }
    }

    fn mcts_policy(env: &dyn Environment, state: Vec<f64>, 
                   state_value_nn: &nn::Sequential, 
                   reward_net: &nn::Sequential) -> usize {
        let root = MuZeroNode::new(state, false, 0., 0, None, env.action_dim(), env.state_dim());

        for _ in 0..MAX_ITERATIONS {
            let selected_node = MuZeroNode::selection(Rc::clone(&root));
            // let expanded_node = MctsTreeNode::expansion(selected_node, env);

            let terminal_state = selected_node.borrow().terminal_state;
            let expanded_node = match terminal_state {
                true => selected_node,
                false => MuZeroNode::expansion(selected_node, env, reward_net),
            };

            let reward = expanded_node.borrow_mut().simulation(state_value_nn);
            expanded_node.borrow_mut().backpropagation(reward);
        }

        let root_ref = root.borrow();
        let best_child = root_ref.children.iter().max_by_key(|(_, c)| c.borrow().visit_count);

        best_child.unwrap().0.clone()
    }
}




/// A partial implementation of the MuZero algorithm.
///
/// Due to training difficulties steming from the compexity of this algorithm, this implementation is 
/// a full MuZero, but only partial. The dynamics network is not used in the MCTS, since I could not get it 
/// to train properly.
pub struct MuZeroAgent {
    epsilon_soft: f64,
    action_dim: usize,
    env: Box<dyn Environment>,

    representation_net: nn::Sequential,
    dynamics_net: nn::Sequential,
    reward_head: nn::Sequential,
    value_head: nn::Sequential, 

    opt: nn::Optimizer,
}

impl MuZeroAgent {
    pub fn new(env: Box<dyn Environment>) -> Self {
        let vs = nn::VarStore::new(Device::Cpu);

        let obs_dim = env.state_dim() as i64;
        let latent_dim = env.state_dim() as i64;
        let action_dim = env.action_dim();

        // obs_dim -> latent_dim
        let representation_net = nn::seq()
            .add(nn::linear(vs.root() / "repr1", obs_dim, 32, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "repr2", 32, 32, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "repr3", 32, 32, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "repr4", 32, latent_dim, Default::default()));

        // (latent_dim + 1) -> latent_dim
        let dynamics_net = nn::seq()
            .add(nn::linear(
                vs.root() / "dyn1",
                latent_dim + 1,
                32,
                Default::default(),
            ))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "dyn2", 32, 32, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "dyn3", 32, 32, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "dyn4", 32, 32, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "dyn5", 32, 32, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "dyn6", 32, latent_dim, Default::default()));

        // (latent_dim + 1) -> 1
        let reward_head = nn::seq()
            .add(nn::linear(vs.root() / "r1", latent_dim + 1, 16, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "r2", 16, 16, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "r3", 16, 16, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "r4", 16, 1, Default::default()));

        // latent_dim -> 1
        let value_head = nn::seq()
            .add(nn::linear(vs.root() / "layer1", env.state_dim() as i64, 24, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "layer2", 24, 24, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(vs.root() / "layer3", 24, 1, Default::default()));


        let opt = nn::Adam::default().build(&vs, 0.001).unwrap();

        MuZeroAgent {
            epsilon_soft: 0.3,
            action_dim,
            env,
            representation_net,
            dynamics_net,
            reward_head,
            value_head,
            opt,
        }
    }

    pub fn get_string_type(&self) -> String {
        format!("MuZero")
    }

    fn forward_value_head(state: &Vec<f64>, value_head: &nn::Sequential) -> Tensor {
        let state_tensor = Tensor::from_slice(state).view([1, state.len() as i64]);
        assert_eq!(state_tensor.size(), [1, state.len() as i64], "State tensor must have shape [1, state_dim]");
        let out = state_tensor.to_kind(Kind::Float).apply(value_head).to_kind(Kind::Double);
        assert_eq!(out.size(), [1, 1], "Output tensor must have shape [1, 1]");

        out
    }
    
    fn forward_reward_head(state: &Vec<f64>, action: usize, reward_head: &nn::Sequential) -> Tensor {
        let state_tensor = Tensor::from_slice(state).view([1, state.len() as i64]);
        let action_tensor = Tensor::from_slice(&[action as f64]).view([1, 1]);
        let cat_tensor = Tensor::cat(&[state_tensor, action_tensor], 1).to_kind(Kind::Float);
        assert_eq!(cat_tensor.size(), [1, state.len() as i64 + 1], "State tensor must have shape [1, state_dim + 1]");
        let out = cat_tensor.apply(reward_head).to_kind(Kind::Double);
        assert_eq!(out.size(), [1, 1], "Output tensor must have shape [1, 1]");

        out
    }

    fn select_action(&mut self, state: &Vec<f64>, greedy: bool) -> usize {
        if !greedy && rand::random::<f64>() < self.epsilon_soft {
            return rand::rng().random_range(0..=1);
        }

        let action = MuZeroNode::mcts_policy(self.env.as_ref(), state.clone(), &self.value_head, &self.reward_head);

        action
    }
    

    pub fn train(&mut self, episodes: usize, mut logger: Option<&mut Logger>) {
        let gamma_discount = 0.99;

        let mut latest_averate_reward = 0.0;
        
        for episode_i in 0..episodes {
            // epsilon decay
            if self.epsilon_soft > 0.01 {
                self.epsilon_soft *= 0.995;
            }
            if episode_i > 3 * episodes / 4 {
                self.epsilon_soft = 0.00;
            }

            let mut state = self.env.reset();
            let mut done = false;
            let mut action = self.select_action(&state, false);
            let mut total_reward = 0.0;

            while !done {
                // Take an action and observe the result.
                let (reward, next_state, d) = self.env.step(action);
                let next_action = self.select_action(&next_state, false);

                total_reward += reward;

                
                // Loss of state value
                let target = if d {
                    Tensor::from(reward)
                } else {
                    Tensor::from(reward) + gamma_discount * MuZeroAgent::forward_value_head(&next_state, &self.value_head)
                };

                let state_value_prediction = MuZeroAgent::forward_value_head(&state, &self.value_head);
                let state_valueloss = (state_value_prediction - target.detach()).square();
                
                //Loss of reward
                
                let reward_prediction = MuZeroAgent::forward_reward_head(&state, action, &self.reward_head);
                let reward_target = Tensor::from(reward);
                
                let reward_loss = (reward_prediction - reward_target.detach()).square();
                
                let total_loss = state_valueloss + reward_loss;
                
                self.opt.zero_grad();
                total_loss.backward();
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
            const PRINT_INTERVAL: usize = 4;
            if episode_i != 0 && episode_i % PRINT_INTERVAL == 1 {
                println!("Episode: {}, Average Reward: {}, Epsilon: {}", episode_i, latest_averate_reward / PRINT_INTERVAL as f64, self.epsilon_soft);
                latest_averate_reward = 0.0;
            }
        }
    }

    pub fn benchmark(&mut self, mut env: Box<dyn Environment>) -> f64 {
        let mut state = env.reset();
        let mut done = false;
        let mut action = self.select_action(&state, true);
        let mut total_reward = 0.0;
        while !done {
            // Take an action and observe the result.
            let (reward, next_state, d) = env.step(action);
            total_reward += reward;
            state = next_state;
            action = self.select_action(&state, true);
            done = d;
        }

        total_reward
    }
}

impl Agent for MuZeroAgent {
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
