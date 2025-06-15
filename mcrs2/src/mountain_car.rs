use ordered_float::OrderedFloat;
use gym_rs::core::Env;
use gym_rs::envs::classical_control::mountain_car::{MountainCarEnv, MountainCarObservation};
use gym_rs::spaces::BoxR;
use gym_rs::utils::renderer::RenderMode;
use crate::environment::Environment;

pub struct MountainCar {
    gym_rs_mountain_car: MountainCarEnv,
    steps: usize,
}

impl MountainCar {
    pub fn new(render_mode: RenderMode) -> Self {
        let mut new = MountainCar {
            gym_rs_mountain_car: MountainCarEnv::new(render_mode),
            steps: 0,
        };
        new.reset();
        new
    }

    pub fn change_render_mode(&mut self, render_mode: RenderMode) {
        self.gym_rs_mountain_car.render_mode = render_mode;
    }

    pub fn reset(&mut self) -> Vec<f64> {
        let (obs, _) = self.gym_rs_mountain_car.reset(None, false, None);
        self.steps = 0;

        obs.into()
    }

    pub fn step(&mut self, action: usize) -> (f64, Vec<f64>, bool) {
        // let mut rewards: Vec<f64> = Vec::new();
        // let mut obs: Vec<f64> = Vec::new();
        // let mut done = false;
        //
        // for _ in 0..4 {
        //     let (r, o, d) = self.step_once(action);
        //
        //     rewards.push(r);
        //     obs = o;
        //     done = d;
        //
        //     if d {
        //         break
        //     }
        // }
        //
        // (rewards.iter().sum(), obs, done)

        self.step_once(action)
    }

    pub fn step_once(&mut self, action: usize) -> (f64, Vec<f64>, bool) {
        let r = self.gym_rs_mountain_car.step(action);

        let mut reward = r.reward.0;

        let done = r.done;
        let obs: Vec<f64> = r.observation.into();

        let position = Into::<Vec<f64>>::into(r.observation).get(0).unwrap_or(&0f64).clone();

        let total_reward = if done {
            position + 1000.
        } else {
            position
        };

        self.steps += 1;

        (total_reward, obs, done || self.steps >= 600)
    }
}

impl Environment for MountainCar {
    fn reset(&mut self) -> Vec<f64> {
        self.reset()
    }

    fn step(&mut self, action: usize) -> (f64, Vec<f64>, bool) {
        self.step(action)
    }

    fn state_dim(&self) -> usize {
        2
    }

    fn action_dim(&self) -> usize {
        3
    }
    
    fn env_string(&self) -> String {
        "MountainCar".to_string()
    }
    
    fn simulate_step(&self, state: Vec<f64>, action: usize) -> (f64, Vec<f64>, bool) {
        unimplemented!()
    }
}
