use polars::prelude::*;
use serde::{Serialize, Deserialize};
use plotly::{Plot, Scatter, common::Mode, ImageFormat};
use std::fs;
use chrono::Local;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RLDataPoint {
    episode: u32,
    reward: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Logger {
    data: Vec<RLDataPoint>,
    method_name: String,
}

const PLOTS_DIR: &str = "mcrs2/plots/";
const RESULTS_DIR: &str = "mcrs2/results/";


impl Logger {
    pub fn new(method_name: &str) -> Self {
        if let Ok(false) = fs::exists(PLOTS_DIR) {
            fs::create_dir(PLOTS_DIR).expect("Failed to create plots directory");
        }

        if let Ok(false) = fs::exists(RESULTS_DIR) {
            fs::create_dir(RESULTS_DIR).expect("Failed to create results directory");
        }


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
        let filename = format!("{}/{}-{}.png", PLOTS_DIR, datetime, self.method_name);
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
        let filename = format!("{}/{}-{}-SMOOTH.png", PLOTS_DIR, datetime, self.method_name);
        
        plot.write_image(&filename, ImageFormat::PNG, 800, 600, 1.);
    }
    
    pub fn plot_extra_smooth(&self, window: usize) {
        let episodes: Vec<u32> = self.data.iter().map(|d| d.episode).collect();
        let rewards: Vec<f64> = self.data.iter().map(|d| d.reward).collect();

        let smoothed_rewards: Vec<f64> = rewards
            .windows(2 * window)
            .map(|w| {
                let mut sorted: Vec<f64> = w.to_vec();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap()); // Sort in ascending order

                let upper_half = &sorted[window..];
                let sum: f64 = upper_half.iter().copied().sum();
                sum / upper_half.len() as f64
            })
            .collect();

        let trace = Scatter::new(episodes, smoothed_rewards)
            .mode(Mode::Markers)
            .name("Smoothed Reward per Episode");

        let mut plot = Plot::new();
        plot.add_trace(trace);

        let datetime = Local::now().format("%Y-%m-%d_%H-%M-%S").to_string();
        let filename = format!("{}/{}-{}-EXTRASMOOTH.png", PLOTS_DIR, datetime, self.method_name);

        plot.write_image(&filename, ImageFormat::PNG, 800, 600, 1.);
    }
    
    
    pub fn average_loggers(loggers: Vec<Logger>) -> Logger {
        let logger = &loggers[0];
        let mut avg_logger = Logger::new(&(logger.method_name.clone() + "-AVG"));
        
        let mut sum_rewards: Vec<f64>  = vec![0.0; logger.data.len()];
        
        for logger in loggers.iter() {
            for (i, data_point) in logger.data.iter().enumerate() {
                sum_rewards[i] += data_point.reward;
            }
        }
        
        for (i, data_point) in logger.data.iter().enumerate() {
            let avg_reward = sum_rewards[i] / loggers.len() as f64;
            avg_logger.log(data_point.episode, avg_reward);
        }
        
        avg_logger
    }
    
    pub fn export_data(&self) -> PolarsResult<()> {
        let mut df = df![
            "episode" => self.data.iter().map(|d| d.episode).collect::<Vec<_>>(),
            "reward" => self.data.iter().map(|d| d.reward).collect::<Vec<_>>(),
        ]?;

        let datetime = Local::now().format("%Y-%m-%d_%H-%M-%S").to_string();
        let filename = format!("{}/{}-{}.csv", RESULTS_DIR, datetime, self.method_name);
        
        let mut file = fs::File::create(filename)?;
        CsvWriter::new(&mut file)
            .include_header(true)
            .finish(&mut df)?;

        Ok(())
    }
}
