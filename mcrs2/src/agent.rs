use crate::environment::Environment;
use crate::logger;

pub trait Agent {
    fn get_string_type(&self) -> String;
    fn train(&mut self, episodes: usize, logger: Option<&mut logger::Logger>);
    fn benchmark(&mut self, env: Box<dyn Environment>) -> f64;
}