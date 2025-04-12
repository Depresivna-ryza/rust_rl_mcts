use std::f64::consts::PI;
use gym_rs::core::Env;
use gym_rs::envs::classical_control::cartpole::{CartPoleEnv, CartPoleObservation};
use gym_rs::spaces::BoxR;
use gym_rs::utils::renderer::RenderMode;
use ordered_float::OrderedFloat;
use crate::environment::Environment;

pub struct CartPole {
    gym_rs_cartpole: CartPoleEnv,
    steps: usize,
}

impl CartPole {
    pub fn new(render_mode: RenderMode) -> Self {
        let mut new = CartPole {
            gym_rs_cartpole: CartPoleEnv::new(render_mode),
            steps: 0,
        };
        new.reset();
        new
    }

    pub fn change_render_mode(&mut self, render_mode: RenderMode) {
        self.gym_rs_cartpole.render_mode = render_mode;
    }

    pub fn reset(&mut self) -> Vec<f64> {
        let observation_bound = CartPoleObservation::new(
            OrderedFloat(0.2),
            OrderedFloat(0.001),
            OrderedFloat(0.1),
            OrderedFloat(0.001),
        );
        let initial_state_bounds = BoxR::new(-observation_bound, observation_bound);
        
        let (obs, _) = self.gym_rs_cartpole.reset(None, false, Some(initial_state_bounds));
        self.steps = 0;

        obs.into()
    }

    pub fn step(&mut self, action: usize) -> (f64, Vec<f64>, bool) {
        let mut rewards: Vec<f64> = Vec::new();
        let mut obs: Vec<f64> = Vec::new();
        let mut done = false;


        for _ in 0..4 {
            let (r, o, d) = self.step_once(action);

            rewards.push(r);
            obs = o;
            done = d;

            if d {
                break
            }

        }

        let mut reward = rewards.iter().sum::<f64>() / rewards.len() as f64;

        (reward, obs, done)
    }


    pub fn step_once(&mut self, action: usize) -> (f64, Vec<f64>, bool) {
        let r = self.gym_rs_cartpole.step(action);

        let mut reward = r.reward.0;
        let mut reward_multiplier = 1. - Into::<Vec<f64>>::into(r.observation).get(0).unwrap_or(&0f64).clone().abs() / 4.;
        reward_multiplier *= 1. - Into::<Vec<f64>>::into(r.observation).get(2).unwrap_or(&0f64).clone().abs() / (12. * 3. * PI / 360.);

        reward *= reward_multiplier;

        let done = r.done;
        let obs: Vec<f64> = r.observation.into();

        self.steps += 1;

        (reward, obs, done || self.steps >= 1000)
    }
}

impl Environment for CartPole {
    fn reset(&mut self) -> Vec<f64> {
        self.reset()
    }

    fn step(&mut self, action: usize) -> (f64, Vec<f64>, bool) {
        self.step(action)
    }
}
