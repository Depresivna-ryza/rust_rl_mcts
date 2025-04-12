use polars::prelude::*;
use serde::{Serialize, Deserialize};
use plotly::{Plot, Scatter, common::Mode, ImageFormat};
use std::fs;
use chrono::Local;

#[derive(Debug, Serialize, Deserialize)]
struct RLDataPoint {
    episode: u32,
    reward: f64,
}

pub struct Logger {
    data: Vec<RLDataPoint>,
    method_name: String,
}

const PLOTS_DIR: &str = "mcrs2/plots/";

impl Logger {
    pub fn new(method_name: &str) -> Self {
        Self { data: Vec::new(), method_name: method_name.to_string() }
    }

    pub fn log(&mut self, episode: u32, reward: f64) {
        self.data.push(RLDataPoint { episode, reward });
    }

    pub fn export(&self, filename: &str) -> PolarsResult<()> {
        let df = df![
            "episode" => self.data.iter().map(|d| d.episode).collect::<Vec<_>>(),
            "reward" => self.data.iter().map(|d| d.reward).collect::<Vec<_>>(),
        ]?;

        // let json = serde_json::to_string(df)?;
        // fs::write(filename, json)?;

        Ok(())
    }

    pub fn plot(&self) {
        let episodes: Vec<u32> = self.data.iter().map(|d| d.episode).collect();
        let rewards: Vec<f64> = self.data.iter().map(|d| d.reward).collect();

        let trace = Scatter::new(episodes, rewards)
            .mode(Mode::Markers)
            .name("Reward per Episode");

        let mut plot = Plot::new();
        plot.add_trace(trace);

        let datetime = Local::now().format("%Y-%m-%d_%H-%M-%S").to_string();
        let filename = format!("{}/{}-{}.png", PLOTS_DIR, self.method_name, datetime);
        // plot.write_image(&filename, 800, 600, plotly::ImageFormat::PNG).unwrap();
        
        plot.write_image(&filename, ImageFormat::PNG, 800, 600, 1.);
    }
    
    pub fn plot_smooth(&self, window: usize) {
        let episodes: Vec<u32> = self.data.iter().map(|d| d.episode).collect();
        let rewards: Vec<f64> = self.data.iter().map(|d| d.reward).collect();

        let smoothed_rewards: Vec<f64> = rewards.windows(window)
            .map(|w| w.iter().sum::<f64>() / window as f64)
            .collect();

        let trace = Scatter::new(episodes, smoothed_rewards)
            .mode(Mode::Markers)
            .name("Smoothed Reward per Episode");

        let mut plot = Plot::new();
        plot.add_trace(trace);

        let datetime = Local::now().format("%Y-%m-%d_%H-%M-%S").to_string();
        let filename = format!("{}/{}-{}-SMOOTH.png", PLOTS_DIR, self.method_name, datetime);
        
        plot.write_image(&filename, ImageFormat::PNG, 800, 600, 1.);
    }
    
    pub fn plot_extra_smooth(&self, window: usize) {
        let episodes: Vec<u32> = self.data.iter().map(|d| d.episode).collect();
        let rewards: Vec<f64> = self.data.iter().map(|d| d.reward).collect();

        let smoothed_rewards: Vec<f64> = rewards.windows(window).collect::<Vec<_>>().windows(window)
            .map( |w| {
                let sum: f64 = w.iter().flat_map(|&x| x).sum();
                sum / (window * window) as f64
            })
            .collect();

        let trace = Scatter::new(episodes, smoothed_rewards)
            .mode(Mode::Markers)
            .name("Smoothed Reward per Episode");

        let mut plot = Plot::new();
        plot.add_trace(trace);

        let datetime = Local::now().format("%Y-%m-%d_%H-%M-%S").to_string();
        let filename = format!("{}/{}-{}-EXTRASMOOTH.png", PLOTS_DIR, self.method_name, datetime);

        plot.write_image(&filename, ImageFormat::PNG, 800, 600, 1.);
    }
}
