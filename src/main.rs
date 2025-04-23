use gym_rs::utils::renderer::RenderMode;
use crate::alphazero::AlphaZeroAgent;
use crate::cartpole::CartPole;
use crate::environment::Environment;
use crate::mcts::MctsTreeNode;
use crate::mountain_car::MountainCar;
use crate::muzero::MuZeroAgent;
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
mod muzero;

fn main() {
    let env = CartPole::new(RenderMode::None);
    let env_string = env.env_string();

    // let mut agent = SarsaAgent::new(0.001, 0.5);
    // let mut agent = RLAgent::new(0.001, 0.3, AgentType::Sarsa, 2, 3);
    // let mut agent = RLAgent::new(0.001, 0.5, AgentType::MonteCarlo);

    // let mut agent = QLearningAgent::new(AgentType::QLearning, Box::new(env));
    // let mut agent = AlphaZeroAgent::new(Box::new(env));
    let mut agent = MuZeroAgent::new(Box::new(env));

    let mut logger = logger::Logger::new(&(agent.get_string_type() + env_string.as_str()));

    agent.train(1000, Some(&mut logger));

    // agent.train(2000, env, None);

    logger.plot();
    logger.plot_smooth(30);
    logger.plot_extra_smooth(30);
    logger.export_data().unwrap();

    let mut total = 0.;

    for i in 0..10 {
        let env = CartPole::new(RenderMode::None);
        let reward_benchmark = agent.benchmark(Box::new(env));
        total += reward_benchmark;
        println!("Benchmark reward: {}", reward_benchmark);
    }

    println!("Average reward: {}", total / 10.0);
}

fn main123() {
    let env = CartPole::new(RenderMode::None);
    let env_string = env.env_string();

    let mut logger = logger::Logger::new(&(MctsTreeNode::get_string_type() + env_string.as_str()));

    let mut total = 0.;

    for i in 0..10 {
        let env = CartPole::new(RenderMode::None);
        let reward_benchmark = MctsTreeNode::benchmark(Box::new(env));
        total += reward_benchmark;

        logger.log(i, reward_benchmark);

        println!("ep {}, Benchmark reward: {}", i, reward_benchmark);
    }

    println!("Average reward: {}", total / 10.0);

    logger.plot();
    logger.plot_smooth(5);
    logger.plot_extra_smooth(5);
    logger.export_data().unwrap();
}
