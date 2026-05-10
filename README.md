# **Neural Network from Scratch — NumPy Only**



I built this during my first year of CS because I kept using machine learning libraries without actually understanding what was happening inside them. So I decided to build one myself using only NumPy.

No PyTorch. No TensorFlow. Just math and NumPy.



#### What it does



It's a feedforward neural network that you can train on binary classification problems. I tested it on two datasets — make\_moons and make\_circles from sklearn — and it gets around 97–98% accuracy on both.



##### It supports:



⦿ ReLU, Sigmoid, and Tanh activations

⦿ Mini-batch SGD with momentum

⦿ Any number of hidden layers (you just pass in a list)

⦿ Training curves and decision boundary plots





###### Why I made this



Honestly I got tired of copy-pasting model.fit() and not knowing what was actually happening. I wanted to understand backpropagation for real, not just the theory in a textbook. Writing it out in NumPy forced me to actually get it.

The part that took me the longest to understand was how gradients flow backwards through the layers. Once it clicked it made PyTorch make so much more sense.



###### How to run it



bashgit clone https://github.com/YOUR\_USERNAME/neural-network-numpy

cd neural-network-numpy

pip install -r requirements.txt

python neural\_network.py

It'll train on two datasets and save a plot called results.png when it's done.



###### How to use it in your own code



pythonfrom neural\_network import NeuralNetwork



model = NeuralNetwork(

&#x20;   layer\_sizes=\[2, 32, 16, 1],   # input → hidden → hidden → output

&#x20;   activations=\["relu", "relu", "sigmoid"],

&#x20;   lr=0.05,

&#x20;   momentum=0.9

)



model.fit(X\_train, y\_train, epochs=300, batch\_size=32, X\_val=X\_val, y\_val=y\_val)



predictions = model.predict(X\_test)



###### How it actually works



Each layer does a simple matrix multiplication plus a bias, then passes it through an activation function:

z = X @ W + b

output = activation(z)

During training, it uses backpropagation to figure out how much each weight contributed to the error, then adjusts them using gradient descent. I added momentum so it doesn't get stuck oscillating around the minimum.

Weights are initialized using He initialization for ReLU layers and Xavier for the rest — this matters more than I thought initially, random initialization without this made training really unstable.



###### Results



DatasetValidation Accuracymake\_moons\~98%make\_circles\~97%



##### What I want to add next



Multi-class classification (need Softmax + categorical cross-entropy)

Dropout for regularization

Adam optimizer

Try it on MNIST





###### Requirements



numpy

matplotlib

scikit-learn



###### License



MIT — do whatever you want with it.

