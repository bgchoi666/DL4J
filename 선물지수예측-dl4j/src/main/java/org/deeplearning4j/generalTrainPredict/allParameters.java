package org.deeplearning4j.generalTrainPredict;

/**
 * Created by LG on 16. 7. 26.
 */
public class allParameters {
    public int nIn = 655; //# of input columns
    public int nOut = 1; //# of outputs
    public String inFile = "D://data/futures655-trend0.txt"; //input, label data file
    public String reFile = "D://data/futures655--trend0-result.txt"; //test result file
    public String confFile = "D://data/conf--trend0.json"; //configuration file
    public String paraFile = "D://data/coefficients--trend0.bin"; //parameter file
    public int lstmLayerSize = 300;					//Number of units in each GravesLSTM layer
    public int miniBatchSize = 24;						//Size of mini batch to use when  training
    public int exampleLength = 200;					//Length of each training example sequence to use. This could certainly be increased
    public int tbpttLength = 20;                       //Length for truncated backpropagation through time. i.e., do parameter updates ever 50 characters
    public int numEpochs = 100;							//Total number of training epochs
    public int generateSamplesEveryNMinibatches = 2;  //How frequently to generate samples from the network? 1000 characters / 50 tbptt length: 20 parameter updates per minibatch
    public int nSamplesToGenerate = 3;					//Number of samples to generate after each training epoch
    public int nStepsToSample = 20;				//Length of each sample to generate
    public String generationInitialization = null;		//Optional character initialization; a random character is used if null
}
