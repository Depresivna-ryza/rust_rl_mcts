use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts;
use std::rc::{Rc, Weak};
use std::usize;
use rand::prelude::{IndexedRandom, IteratorRandom};
use crate::environment::Environment;

const MAX_ITERATIONS: usize = 1_000;
const EXPLORATION_CONSTANT: f64 = 1.0 / consts::SQRT_2;
const MAX_SIMULATION_DEPTH: usize= 5;

pub struct MctsTreeNode {
    state: Vec<f64>,
    children: HashMap<usize, Rc<RefCell<MctsTreeNode>>>,
    parent: Option<Weak<RefCell<MctsTreeNode>>>,
    visit_count: usize,
    reward: f64,
    total_reward: f64,
    action: usize,
    pub terminal_state: bool,
    action_dim: usize,
}

impl MctsTreeNode {
    pub fn new(state: Vec<f64>, terminal_state: bool, reward: f64, action: usize, parent: Option<Weak<RefCell<MctsTreeNode>>>, action_dim: usize) -> Rc<RefCell<MctsTreeNode>> {
        Rc::new(RefCell::new(MctsTreeNode {
            state,
            action_dim,
            children: HashMap::new(),
            parent,
            visit_count: 0,
            reward,
            total_reward: 0f64,
            action,
            terminal_state,
        }))
    }

    pub fn get_string_type() -> String {
        format!("MCTS-{}", MAX_ITERATIONS)
    }

    fn is_leaf(&self) -> bool {
        self.children.is_empty()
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

    fn get_best_child(&self) -> Rc<RefCell<MctsTreeNode>> {
        let mut best_score = f64::NEG_INFINITY;
        let mut best_child: Option<Rc<RefCell<MctsTreeNode>>> = None;

        for child in self.children.values() {
            let score = child.borrow().ucb_score(self.visit_count);
            if score > best_score {
                best_score = score;
                best_child = Some(Rc::clone(child));
            }
        }

        best_child.unwrap()
    }

    fn selection(node: Rc<RefCell<MctsTreeNode>>) -> Rc<RefCell<MctsTreeNode>> {
        if node.borrow().is_expandable() || node.borrow().terminal_state {
            return node;
        }
        let next = node.borrow().get_best_child();

        Self::selection(next)
    }

    fn expansion(node: Rc<RefCell<MctsTreeNode>>, env: &dyn Environment) -> Rc<RefCell<MctsTreeNode>> {
        assert!(node.borrow().is_expandable());
        assert!(!node.borrow().terminal_state);

        let new_action = *node.borrow().expandable_actions().choose(&mut rand::rng()).unwrap();
        // let mut new_state = node.borrow().state.clone();

        // let (reward, done) = new_state.step(new_action);
        let (reward, new_state, done) = env.simulate_step(node.borrow().state.clone(), new_action);
        
        let new_child = MctsTreeNode::new(new_state, done, reward, new_action, Some(Rc::downgrade(&node)), env.action_dim());

        let old_val = node.borrow_mut().children.insert(new_action, new_child);

        assert!(old_val.is_none());

        Rc::clone(node.borrow().children.get(&new_action).unwrap())
    }

    fn simulation(&mut self, env: &dyn Environment) -> f64 {
        let mut state = self.state.clone();
        let mut depth = 0;
        let mut done = false;
        let mut reward: f64 = 0.0;

        while !done && depth < MAX_SIMULATION_DEPTH {
            // let action = usize::random_action();
            let action = (0..self.action_dim).choose(&mut rand::rng()).unwrap();
            // let (r, _obs, d) = state.step(action);
            let (r, next_state, d) = env.simulate_step(state.clone(), action);
            
            done = d;
            // reward.add_discounted(&r, depth);
            
            reward += r;

            depth += 1;
        }

        reward
    }

    fn backpropagation(&mut self, reward: f64) {
        self.visit_count += 1;
        self.total_reward += self.reward + reward;

        if let Some(parent) = self.parent.as_ref() {
            let parent = parent.upgrade().unwrap();

            parent.borrow_mut().backpropagation( self.reward + reward);
        }
    }

    fn mcts_policy(env: &dyn Environment, state: Vec<f64>) -> usize {
        let root = MctsTreeNode::new(state, false, 0., 0, None, env.action_dim());

        for _ in 0..MAX_ITERATIONS {
            let selected_node = MctsTreeNode::selection(Rc::clone(&root));


            // let expanded_node = MctsTreeNode::expansion(selected_node, env);

            let terminal_state = selected_node.borrow().terminal_state;
            let expanded_node = match terminal_state {
                true => selected_node,
                false => MctsTreeNode::expansion(selected_node, env),
            };

            let reward = expanded_node.borrow_mut().simulation(env);
            expanded_node.borrow_mut().backpropagation(reward);
        }

        let root_ref = root.borrow();
        let best_child = root_ref.children.iter().max_by_key(|(_, c)| c.borrow().visit_count);

        best_child.unwrap().0.clone()
    }

    pub fn benchmark(mut env: Box<dyn Environment>) -> f64 {
        let mut state = env.reset();
        let mut done = false;
        let mut action = Self::mcts_policy( env.as_ref(), state.clone());
        let mut total_reward = 0.0;
        while !done {
            // Take an action and observe the result.
            let (reward, next_state, d) = env.step(action);
            total_reward += reward;
            state = next_state;
            action = Self::mcts_policy(env.as_ref(), state.clone());
            done = d;
        }

        total_reward
    }
}
