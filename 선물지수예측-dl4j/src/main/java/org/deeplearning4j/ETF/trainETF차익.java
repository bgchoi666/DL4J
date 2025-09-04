package org.deeplearning4j.ETF;

import org.apache.commons.io.FileUtils;
import org.deeplearning4j.ETF.ETFIterator;
import org.deeplearning4j.nn.api.Layer;
import org.deeplearning4j.nn.api.OptimizationAlgorithm;
import org.deeplearning4j.nn.conf.BackpropType;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.Updater;
import org.deeplearning4j.nn.conf.layers.GravesLSTM;
import org.deeplearning4j.nn.conf.layers.RnnOutputLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.lossfunctions.LossFunctions.LossFunction;

import java.io.*;
import java.nio.charset.Charset;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.sql.Timestamp;
import java.util.Random;

/**futuresLSTM  example
 * @author bgchoi666

   Example: Train a LSTM RNN to predict next day futures-index.
    This work is based on a text file as input data, containg price information of 22 ETFs' difference by FNGUIDE
    Through the provided data, it;'s the goal of this program to predict the next-day maximum (or minium) differences.

    For more details on RNNs in DL4J, see the following:
    http://deeplearning4j.org/usingrnns
    http://deeplearning4j.org/lstm
    http://deeplearning4j.org/recurrentnetwork
 */
public class trainETF차익 {
	public static void main( String[] args ) throws Exception {
		int lstmLayerSize = 200;					//Number of units in each GravesLSTM layer
		int miniBatchSize = 4;						//Size of mini batch to use when  training
		int exampleLength = 200;					//Length of each training example sequence to use. This could certainly be increased
        int tbpttLength = 20;                       //Length for truncated backpropagation through time. i.e., do parameter updates ever 50 characters
		int numEpochs = 100;						//Total number of training epochs
        int generateSamplesEveryNMinibatches = 2;  //How frequently to generate samples from the network? 1000 characters / 50 tbptt length: 20 parameter updates per minibatch
		int nSamplesToGenerate = 3;					//Number of samples to generate after each training epoch
		int nCharactersToSample = 20;				//Length of each sample to generate
		String generationInitialization = null;		//Optional character initialization; a random character is used if null
		// Above is Used to 'prime' the LSTM with a character sequence to continue/complete.
		// Initialization characters must all be in CharacterIterator.getMinimalCharacterSet() by default
		Random rng = new Random(12345);

		//Get a DataSetIterator that handles vectorization of text into something we can use to train
		// our GravesLSTM network.
		ETFIterator iter = getETFIterator(miniBatchSize,exampleLength);
		int nOut = iter.totalOutcomes();

		//Set up network configuration:
		MultiLayerConfiguration conf = new NeuralNetConfiguration.Builder()
			.optimizationAlgo(OptimizationAlgorithm.STOCHASTIC_GRADIENT_DESCENT).iterations(1)
			.learningRate(0.1)
			.rmsDecay(0.95)
			.seed(12345)
			.regularization(true)
			.l2(0.001)
            .weightInit(WeightInit.XAVIER)
            .updater(Updater.RMSPROP)
			.list(3)
			.layer(0, new GravesLSTM.Builder().nIn(iter.inputColumns()).nOut(lstmLayerSize)
					.activation("tanh").build())
			.layer(1, new GravesLSTM.Builder().nIn(lstmLayerSize).nOut(lstmLayerSize)
					.activation("tanh").build())
			.layer(2, new RnnOutputLayer.Builder(LossFunction.MCXENT).activation("softmax")        //MSE + tanh for classification
					.nIn(lstmLayerSize).nOut(nOut).build())
            .backpropType(BackpropType.TruncatedBPTT).tBPTTForwardLength(tbpttLength).tBPTTBackwardLength(tbpttLength)
			.pretrain(false).backprop(true)
			.build();

		MultiLayerNetwork net = new MultiLayerNetwork(conf);
		net.init();
		net.setListeners(new ScoreIterationListener(1));

		//Print the  number of parameters in the network (and for each layer)
		Layer[] layers = net.getLayers();
		int totalNumParams = 0;
		for( int i=0; i<layers.length; i++ ){
			int nParams = layers[i].numParams();
			System.out.println("Number of parameters in layer " + i + ": " + nParams);
			totalNumParams += nParams;
		}
		System.out.println("Total number of network parameters: " + totalNumParams);

        System.out.println("start time: "  + new Timestamp(System.currentTimeMillis()));
		//Do training, and then generate and print samples from network
        int miniBatchNumber = 0;
		for( int i=0; i<numEpochs; i++ ){
            while(iter.hasNext()){
                DataSet ds = iter.next();
                net.fit(ds);
                if(++miniBatchNumber % generateSamplesEveryNMinibatches == 0){
                    System.out.println("--------------------");
                    System.out.println("Completed " + miniBatchNumber + " minibatches of size " + miniBatchSize + "x" + exampleLength + " characters" );
                    System.out.println("Sampling from network given initialization \"" + (generationInitialization == null ? "" : generationInitialization) + "\"");
                    String[] samples = samplePredictFromNetwork(generationInitialization,net,iter,rng,nCharactersToSample,nSamplesToGenerate);
                    for( int j=0; j<samples.length; j++ ){
                        System.out.println("----- Sample " + j + " -----");
                        System.out.println(samples[j]);
                        System.out.println();
                    }
                }
            }

			iter.reset();	//Reset iterator for another epoch
		}

        System.out.println("\n\nExample complete");



	    //saved network test
        System.out.println("From Trained Network, Randomly Selected Sample Test------------");

        try {
            ////////////////////////////////////////////////////////////////
            BufferedWriter out = new BufferedWriter(new FileWriter("D://data/ETF차익-최대-result.txt"));

            for (int n=1;n<=100;n++) {
                String[] samples = samplePredictFromNetwork(generationInitialization, net, iter, rng, nCharactersToSample, nSamplesToGenerate);

                for (int j = 0; j < samples.length; j++) {
                    out.write(samples[j]);
                    out.newLine();
                }
            }
            out.close();
            ////////////////////////////////////////////////////////////////
        } catch (IOException e) {
            System.err.println(e); // 에러가 있다면 메시지 출력
            System.exit(1);
        }
        System.out.println("Test 결과 saved to D://data/ETF차익-최대-result.txt");

        //네트워크 파라미터 저장
        try(DataOutputStream dos = new DataOutputStream(Files.newOutputStream(Paths.get("D://data/coefficients.bin")))){
            Nd4j.write(net.params(),dos);
        }
        //네트워크 Configuration 저장
        FileUtils.write(new File("D://data/conf.json"), net.getLayerWiseConfigurations().toJson());

        System.out.println("network is succesfully saved");
        System.out.println("end time: "  + new Timestamp(System.currentTimeMillis()));
	}

	/** Downloads Shakespeare training data and stores it locally (temp directory). Then set up and return a simple
	 * DataSetIterator that does vectorization based on the text.
     * @param miniBatchSize Number of text segments in each training mini-batch
     * @param sequenceLength Number of characters in each text segment.
     */
	private static ETFIterator getETFIterator(int miniBatchSize, int sequenceLength) throws Exception{
        //코스피200, 선물 일자별 data 로부터 StringIterator 생성
		String fileLocation = "D:/data/ETF차익-최대.txt";	//Storage location from downloaded file
		File f = new File(fileLocation);

		if(!f.exists()) throw new IOException("File does not exist: " + fileLocation);	//Download problem?
        else System.out.println("data file is successfully loaded from " + fileLocation);

		return new ETFIterator(fileLocation, Charset.forName("UTF-8"),
				miniBatchSize, sequenceLength, new Random(12345));
	}

	/** Generate a sample from the network, given an (optional, possibly null) initialization. Initialization
	 * can be used to 'prime' the RNN with a sequence you want to extend/continue.<br>
	 * Note that the initalization is used for all samples
	 * @param initialization String, may be null. If null, select a random character as initialization for all samples
	 * @param charactersToSample Number of characters to sample from network (excluding initialization)
	 * @param net MultiLayerNetwork with one or more GravesLSTM/RNN layers and a softmax output layer
	 * @param iter StringIterator. Used for going from indexes back to characters
	 */
	private static String[] samplePredictFromNetwork(String initialization, MultiLayerNetwork net,
                                                        ETFIterator iter, Random rng, int charactersToSample, int numSamples ){
		//Set up initialization. If no initialization: use a random character
		if( initialization == null ){
			initialization = String.valueOf(iter.getRandomCharacter());
		}

		//Create input for initialization
		INDArray initializationInput = Nd4j.zeros(numSamples, iter.inputColumns(), 20);

        int n = iter.totalOutcomes();

        String[] allLines = iter.getRandomCharacter();
        String[] inputs = new String[numSamples];
        String[][] target = new String[numSamples][];
        for (int i=0; i<numSamples; i++) target[i] = new String[n+1];

        int m = (allLines.length-20)/3-1;
        int rn = (int)(Math.random() * m);
        for( int i=0; i<20;i++ ){
			for( int j=0; j<numSamples; j++ ){
                inputs[j] = allLines[rn+j*m+i];
                String[] input = inputs[j].split("\t");
                for(int k =1;k<232;k++) {
                    initializationInput.putScalar(new int[]{j, k - 1, i}, Double.parseDouble(input[k]));
                }
                if (i == 19) {
                    for (int k = 1; k <= n; k++) target[j][k] = input[k + 231];
                    target[j][0] = new Integer(rn+j*m + 20).toString();
                }
            }
		}

		//Sample from network, one example ( containing 20 time-series input data)  at a time (for all samples)
		net.rnnClearPreviousState();
		INDArray output = net.rnnTimeStep(initializationInput);
		output = output.tensorAlongDimension(output.size(2)-1,1,0);	//Gets the last time step output

        //Output is a probability distribution. Sample from this for each example we want to generate, and add it to the new input
        //done by parallel
        String[] out = new String[numSamples];
        for( int s=0; s<numSamples; s++ ){
            out[s] = "";
            for (int i=0; i<=n; i++) {
                out[s] += target[s][i] + "  \t";
            }
            for( int j=0; j<n; j++ ) out[s] += new Double(output.getDouble(s,j)).toString() + "  \t";
        }
		return out;
	}

}
