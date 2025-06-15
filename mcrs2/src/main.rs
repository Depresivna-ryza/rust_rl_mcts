// use gym_rs::utils::renderer::RenderMode;
// use crate::alphazero::AlphaZeroAgent;
// use crate::cartpole::CartPole;
// use crate::environment::Environment;
// use crate::mcts::MctsTreeNode;
// use crate::mountain_car::MountainCar;
// use crate::muzero::MuZeroAgent;
// use crate::qlearning::{AgentType, QLearningAgent};
// use crate::sarsa::SarsaAgent;
// use crate::rl_agent::{RLAgent};
//
// mod tch_rs_test;
// mod sarsa;
// mod cartpole;
// mod logger;
// mod rl_agent;
// mod environment;
// mod mountain_car;
// mod qlearning;
// mod mcts;
// mod alphazero;
// mod muzero;
//
// fn main() {
//     let env = CartPole::new(RenderMode::None);
//     let env_string = env.env_string();
//
//     // let mut agent = SarsaAgent::new(0.001, 0.5);
//     // let mut agent = RLAgent::new(0.001, 0.3, AgentType::Sarsa, 2, 3);
//     // let mut agent = RLAgent::new(0.001, 0.5, AgentType::MonteCarlo);
//
//     let mut agent = QLearningAgent::new(AgentType::Sarsa, Box::new(env));
//     // let mut agent = AlphaZeroAgent::new(Box::new(env));
//     // let mut agent = MuZeroAgent::new(Box::new(env));
//
//     let mut logger = logger::Logger::new(&(agent.get_string_type() + env_string.as_str()));
//
//     agent.train(40000, Some(&mut logger));
//
//     // agent.train(2000, env, None);
//
//     logger.plot();
//     logger.plot_smooth(30);
//     logger.plot_extra_smooth(30);
//     logger.export_data().unwrap();
//
//     let mut total = 0.;
//
//     for i in 0..10 {
//         let env = CartPole::new(RenderMode::None);
//         let reward_benchmark = agent.benchmark(Box::new(env));
//         total += reward_benchmark;
//         println!("Benchmark reward: {}", reward_benchmark);
//     }
//
//     println!("Average reward: {}", total / 10.0);
// }
//
// fn main123() {
//     let env = CartPole::new(RenderMode::None);
//     let env_string = env.env_string();
//
//     let mut logger = logger::Logger::new(&(MctsTreeNode::get_string_type() + env_string.as_str()));
//
//     let mut total = 0.;
//
//     for i in 0..10 {
//         let env = CartPole::new(RenderMode::None);
//         let reward_benchmark = MctsTreeNode::benchmark(Box::new(env));
//         total += reward_benchmark;
//
//         logger.log(i, reward_benchmark);
//
//         println!("ep {}, Benchmark reward: {}", i, reward_benchmark);
//     }
//
//     println!("Average reward: {}", total / 10.0);
//
//     logger.plot();
//     logger.plot_smooth(5);
//     logger.plot_extra_smooth(5);
//     logger.export_data().unwrap();
// }



use clap::{Parser, ValueEnum};
use gym_rs::utils::renderer::RenderMode;
use crate::agent::Agent;
use crate::alphazero::AlphaZeroAgent;
use crate::cartpole::CartPole;
use crate::environment::Environment;
use crate::mcts::MctsTreeNode;
use crate::mountain_car::MountainCar;
use crate::muzero::MuZeroAgent;
use crate::qlearning::{AgentType, QLearningAgent};
use crate::rl_agent::RLAgent;
use crate::sarsa::SarsaAgent;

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
mod agent;

#[derive(Parser, Debug)]
#[clap(author, version, about, long_about = None)]
struct RunConfig {
    #[clap(value_enum)]
    agent: AgentKind,

    #[clap(long, value_enum, default_value_t = EnvKind::Cartpole)]
    env: EnvKind,

    #[clap(long, default_value_t = 10000)]
    episodes: usize,

    #[clap(long, default_value_t = 10)]
    benchmark_runs: usize,

    #[clap(long, default_value = "none", value_enum)]
    render_mode: RenderModeKind,

    #[clap(long, default_value = "human", value_enum)]
    benchmark_render_mode: RenderModeKind,

    #[clap(long, default_value_t = true)]
    log: bool,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum AgentKind {
    Sarsa,
    Qlearning,
    Alphazero,
    MuZero,
    Mcts,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum EnvKind {
    Cartpole,
    Mountaincar,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum RenderModeKind {
    None,
    Human,
    RgbArray,
}


fn main() {
    let config = RunConfig::parse();

    let render_mode = match config.render_mode {
        RenderModeKind::None => RenderMode::None,
        RenderModeKind::Human => RenderMode::Human,
        RenderModeKind::RgbArray => RenderMode::RgbArray,
    };

    let benchmark_render_mode = match config.benchmark_render_mode {
        RenderModeKind::None => RenderMode::None,
        RenderModeKind::Human => RenderMode::Human,
        RenderModeKind::RgbArray => RenderMode::RgbArray,
    };

    let env: Box<dyn Environment> = match config.env {
        EnvKind::Cartpole => Box::new(CartPole::new(render_mode)),
        EnvKind::Mountaincar => Box::new(MountainCar::new(render_mode)),
    };

    let env_string = env.env_string();

    match config.agent {
        AgentKind::Sarsa => {
            let mut agent = QLearningAgent::new(AgentType::Sarsa, env);
            run_train_and_benchmark(&mut agent, config, env_string, benchmark_render_mode);
        }
        AgentKind::Qlearning => {
            let mut agent = QLearningAgent::new(AgentType::QLearning, env);
            run_train_and_benchmark(&mut agent, config, env_string, benchmark_render_mode);
        }
        AgentKind::Alphazero => {
            let mut agent = AlphaZeroAgent::new(env);
            run_train_and_benchmark(&mut agent, config, env_string, benchmark_render_mode);
        }
        AgentKind::MuZero => {
            let mut agent = MuZeroAgent::new(env);
            run_train_and_benchmark(&mut agent, config, env_string, benchmark_render_mode);
        }
        AgentKind::Mcts => {
            let mut logger = if config.log {
                Some(logger::Logger::new(&(MctsTreeNode::get_string_type() + env_string.as_str())))
            } else {
                None
            };
            
            let mut total = 0.0;
            for i in 0..config.benchmark_runs {
                let env: Box<dyn Environment> = match config.env {
                    EnvKind::Cartpole => Box::new(CartPole::new(benchmark_render_mode)),
                    EnvKind::Mountaincar => Box::new(MountainCar::new(benchmark_render_mode)),
                };
            
                let reward = MctsTreeNode::benchmark(env);
                total += reward;
                println!("Run {}: Reward = {}", i, reward);
            
                if let Some(ref mut l) = logger {
                    l.log(i as u32, reward);
                }
            }
            
            if let Some(mut l) = logger {
                l.plot();
                l.plot_smooth(5);
                l.plot_extra_smooth(5);
                l.export_data().unwrap();
                println!("Training completed for agent: {}", MctsTreeNode::get_string_type());
                println!("Data saved to /results and /plots directories.");
            }
            
            println!("Average reward: {}", total / config.benchmark_runs as f64);
        }
    }
}

fn run_train_and_benchmark<A: Agent>(agent: &mut A, config: RunConfig, env_string: String, benchmark_render_mode: RenderMode) {
    let mut logger = if config.log {
        Some(logger::Logger::new(&(agent.get_string_type() + env_string.as_str())))
    } else {
        None
    };

    agent.train(config.episodes, logger.as_mut());

    if let Some(ref mut l) = logger {
        l.plot();
        l.plot_smooth(30);
        l.plot_extra_smooth(30);
        l.export_data().unwrap();
        println!("Training completed for agent: {}", agent.get_string_type());
        println!("Data saved to /results and /plots directories.");
    }

    let mut total = 0.0;
    for i in 0..config.benchmark_runs {
        let env: Box<dyn Environment> = match config.env {
            EnvKind::Cartpole => Box::new(CartPole::new( benchmark_render_mode)),
            EnvKind::Mountaincar => Box::new(MountainCar::new(benchmark_render_mode)),
        };

        let reward = agent.benchmark(env);
        total += reward;
        println!("Benchmark run {}: Reward = {}", i, reward);
    }

    println!("Average reward: {}", total / config.benchmark_runs as f64);
}
