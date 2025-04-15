use gym_rs::utils::renderer::RenderMode;
use crate::cartpole::CartPole;
use crate::environment::Environment;
use crate::mcts::MctsTreeNode;
use crate::mountain_car::MountainCar;
use crate::qlearning::{AgentType, QLearningAgent};
use crate::sarsa::SarsaAgent;
use crate::rl_agent::{RLAgent};

mod tch_rs_test;
mod sarsa;
mod cartpole;
mod logger;
mod rl_agent;
mod environment;
mod mountain_car;
mod qlearning;
mod mcts;
mod alphazero;

fn main() {
    let env = CartPole::new(RenderMode::None);
    let env_string = env.env_string();

    // let mut agent = SarsaAgent::new(0.001, 0.5);
    // let mut agent = RLAgent::new(0.001, 0.3, AgentType::Sarsa, 2, 3);
    // let mut agent = RLAgent::new(0.001, 0.5, AgentType::MonteCarlo);
    let mut agent = QLearningAgent::new(AgentType::Sarsa, Box::new(env));
    let mut logger = logger::Logger::new(&(agent.get_string_type() + env_string.as_str()));

    agent.train(3000, Some(&mut logger));

    // agent.train(2000, env, None);

    logger.plot();
    logger.plot_smooth(30);
    logger.plot_extra_smooth(30);


    for i in 0..10 {
        let env = CartPole::new(RenderMode::Human);
        let reward_benchmark = agent.benchmark(Box::new(env));
        println!("Benchmark reward: {}", reward_benchmark);
    }
}

fn main2() {
    for i in 0..10 {
        let env = CartPole::new(RenderMode::Human);

        let reward_benchmark = MctsTreeNode::benchmark(Box::new(env));
        println!("Benchmark reward: {}", reward_benchmark);
    }
}
