use gym_rs::utils::renderer::RenderMode;
use crate::sarsa::SarsaAgent;
use crate::rl_agent::{AgentType, RLAgent};

mod tch_rs_test;
mod sarsa;
mod cartpole;
mod logger;
mod rl_agent;

fn main() {
    // let mut agent = SarsaAgent::new(0.001, 0.5);
    // let mut sarsa_agent = RLAgent::new(0.001, 0.5, AgentType::Sarsa);
    let mut agent = RLAgent::new(0.001, 0.5, AgentType::MonteCarlo);
    
    // let mut sarsa_logger = logger::Logger::new("sarsa_cartpole");
    let mut logger = logger::Logger::new("monte_carlo_cartpole");
    
    let env = cartpole::CartPole::new(RenderMode::None);
    agent.train(8000, env, Some(&mut logger));

    logger.plot();
    logger.plot_smooth(30);
    logger.plot_extra_smooth(30)
}
