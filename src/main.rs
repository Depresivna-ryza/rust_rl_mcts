use gym_rs::utils::renderer::RenderMode;
use crate::mountain_car::MountainCar;
use crate::sarsa::SarsaAgent;
use crate::rl_agent::{AgentType, RLAgent};

mod tch_rs_test;
mod sarsa;
mod cartpole;
mod logger;
mod rl_agent;
mod environment;
mod mountain_car;

fn main() {
    // let mut agent = SarsaAgent::new(0.001, 0.5);
    let mut agent = RLAgent::new(0.001, 0.3, AgentType::Sarsa, 2, 3);
    // let mut agent = RLAgent::new(0.001, 0.5, AgentType::MonteCarlo);
    
    let mut logger = logger::Logger::new(&(agent.get_string_type() + "mountain_car"));

    let env = MountainCar::new(RenderMode::None);


    agent.train(2000, env, Some(&mut logger));
    // agent.train(2000, env, None);

    logger.plot();
    logger.plot_smooth(30);
    logger.plot_extra_smooth(30)
}
