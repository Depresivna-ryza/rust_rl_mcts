use gym_rs::core::Env;
use gym_rs::envs::classical_control::cartpole::CartPoleEnv;
use gym_rs::utils::renderer::RenderMode;

pub struct CartPole {
    gym_rs_cartpole: CartPoleEnv,
}

impl CartPole {
    pub fn new(render_mode: RenderMode) -> Self {
        CartPole {
            gym_rs_cartpole: CartPoleEnv::new(render_mode),
        }
    }
    
    pub fn change_render_mode(&mut self, render_mode: RenderMode) {
        self.gym_rs_cartpole.render_mode = render_mode;
    }

    pub fn reset(&mut self) -> Vec<f64> {
        let (obs, _) = self.gym_rs_cartpole.reset(None, false, None);
        
        obs.into()
    }

    pub fn step(&mut self, action: usize) -> (f64, Vec<f64>, bool) {
        let r = self.gym_rs_cartpole.step(action);
        
        let reward = r.reward;
        let done = r.done;
        let obs: Vec<f64> = r.observation.into();
        
        (reward.0, obs, done)
    }
}