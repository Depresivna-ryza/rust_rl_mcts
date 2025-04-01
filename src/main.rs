use gym_rs::utils::renderer::RenderMode;
use crate::sarsa::SarsaAgent;

mod tch_rs_test;
mod sarsa;
mod cartpole;

fn main() {
    let mut agent = SarsaAgent::new(0.001, 0.1);
    
    
    loop {
        let env_human = cartpole::CartPole::new(RenderMode::Human);
        let env = cartpole::CartPole::new(RenderMode::None);
    
        agent.train(1000, env);
        agent.train(10, env_human);
        
    }
}
