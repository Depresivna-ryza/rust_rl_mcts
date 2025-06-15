pub trait Environment {
    fn reset(&mut self) -> Vec<f64>;
    fn step(&mut self, action: usize) -> (f64, Vec<f64>, bool);
    
    fn state_dim(&self) -> usize;
    fn action_dim(&self) -> usize;
    
    fn simulate_step(&self, state: Vec<f64>, action: usize) -> (f64, Vec<f64>, bool);
    
    fn env_string(&self) -> String;
}
