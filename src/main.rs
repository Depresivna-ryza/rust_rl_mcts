use gym_rs::utils::renderer::RenderMode;
use crate::sarsa::SarsaAgent;

mod tch_rs_test;
mod sarsa;
mod cartpole;
mod logger;

fn main() {
    let mut agent = SarsaAgent::new(0.001, 0.5);
    let mut logger = logger::Logger::new("sarsa_cartpole");

    let env = cartpole::CartPole::new(RenderMode::None);
    agent.train(1500, env, Some(&mut logger));

    logger.plot();
    logger.plot_smooth(30);
    logger.plot_extra_smooth(30)
}
