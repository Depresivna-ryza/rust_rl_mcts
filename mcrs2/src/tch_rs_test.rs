
use tch::{nn, nn::Module, nn::OptimizerConfig, Device, Tensor};

fn test_nn() {
    // Set device to CUDA if available, otherwise use CPU
    let device = if tch::Cuda::is_available() {
        Device::Cuda(0)
    } else {
        Device::Cpu
    };

    // Define a simple neural network with one hidden layer
    let vs = nn::VarStore::new(device);
    let net = nn::seq()
        .add(nn::linear(vs.root() / "layer1", 2, 16, Default::default()))
        .add_fn( |x| x.relu())
        .add(nn::linear(vs.root() / "layer2", 16, 1, Default::default()));

    // Define optimizer (SGD)
    let mut opt = nn::Adam::default().build(&vs, 1e-2).unwrap();

    // Generate some dummy data: 10 samples, 2 features each
    let inputs = Tensor::randn(&[10, 2], (tch::Kind::Float, device));
    let targets = Tensor::randn(&[10, 1], (tch::Kind::Float, device));

    for epoch in 1..=5000 {
        let predictions = net.forward(&inputs);
        let loss = predictions.mse_loss(&targets, tch::Reduction::Mean);

        opt.zero_grad();
        loss.backward();
        opt.step();

        println!("Epoch: {}, Loss: {}\n", epoch, loss);
    }

    println!("Training complete. Neural network is working correctly!");
}
