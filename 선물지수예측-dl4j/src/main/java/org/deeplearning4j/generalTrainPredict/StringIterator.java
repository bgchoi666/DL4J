package org.deeplearning4j.generalTrainPredict;

import org.deeplearning4j.datasets.iterator.DataSetIterator;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.api.DataSetPreProcessor;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.io.IOException;
import java.nio.charset.Charset;
import java.nio.file.Files;
import java.util.*;

/** A simple DataSetIterator for use in the trainFuturesInfo.
 * Given a text file and a few options, generate feature vectors and labels for training,
 *
 * Feature vectors and labels are both one-hot vectors of same length
 * @author Alex Black
 */
public class StringIterator implements DataSetIterator {

    //All characters of the input file (after filtering to only those that are valid
	public String[] fileStrings;
    //Length of each example/minibatch (number of characters)
	private int exampleLength;
    //Size of each minibatch (number of examples)
	private int miniBatchSize;
	private Random rng;
    //Offsets for the start of each example
    private LinkedList<Integer> exampleStartOffsets = new LinkedList<>();
    //total # of inputs samples
    int maxSize;
    // # of inputs
    int nIn = new allParameters().nIn;
    //# of outputs
    int nOut = new allParameters().nOut;
    //file list
    List<String> lines;


	/**
	 * @param textFilePath Path to text file to use for generating samples
	 * @param textFileEncoding Encoding of the text file. Can try Charset.defaultCharset()
	 * @param miniBatchSize Number of examples per mini-batch
	 * @param exampleLength Number of characters in each input/output vector
	 * @param rng Random number generator, for repeatability if required
	 * @throws IOException If text file cannot  be loaded
	 */
	public StringIterator(String textFilePath, Charset textFileEncoding, int miniBatchSize, int exampleLength, Random rng)
        throws IOException {
		if( !new File(textFilePath).exists()) throw new IOException("Could not access file (does not exist): " + textFilePath);
		if( miniBatchSize <= 0 ) throw new IllegalArgumentException("Invalid miniBatchSize (must be >0)");
		this.exampleLength = exampleLength;
		this.miniBatchSize = miniBatchSize;
		this.rng = rng;


		//Load file and convert contents to a char[]
		lines = Files.readAllLines(new File(textFilePath).toPath(),textFileEncoding);
		maxSize = lines.size();	//add lines.size() to account for newline characters at end of each line
		fileStrings = new String[maxSize];
        lines.toArray(fileStrings);

        int nBatchSize = (maxSize - 1) / exampleLength - 1;

        for (int i = 0; i<=nBatchSize; i++) exampleStartOffsets.add(i*exampleLength);
        Collections.shuffle(exampleStartOffsets,rng);

      }



	public String[] getRandomCharacter(){
        return fileStrings;
	}

	public boolean hasNext() {
		return exampleStartOffsets.size() > 0;
	}

	public DataSet next() {
		return next(miniBatchSize);
	}

	public DataSet next(int num) {
		if( exampleStartOffsets.size() == 0 ) throw new NoSuchElementException();

        int currMinibatchSize = Math.min(num, exampleStartOffsets.size());
		//Allocate space:
        //Note the order here:
        // dimension 0 = number of examples in minibatch
        // dimension 1 = size of each vector (i.e., number of characters)
        // dimension 2 = length of each time series/example
		INDArray input = Nd4j.zeros(currMinibatchSize,nIn,exampleLength);
		INDArray labels = Nd4j.zeros(currMinibatchSize,nOut,exampleLength);

        for( int i=0; i<currMinibatchSize; i++ ){
            int startIdx = exampleStartOffsets.removeFirst();
            int endIdx = startIdx + exampleLength;

            int c=0;
            for( int j=startIdx; j<endIdx; j++, c++ ){
                String[] input_outputs = fileStrings[j].split("\t");
                String[] inputs = new String[nIn]; String[] outputs = new String[nOut];
                for (int s=1; s<=nIn; s++) {
                    inputs[s - 1] = input_outputs[s];               //s'th' sample input parsing
                }
                for (int s=1; s<=nOut; s++) {
                    outputs[s-1] = input_outputs[nIn + s];        //s'th sample output parsing
                }
                for (int k=0; k < nIn; k++)
                    input.putScalar(new int[]{i,k,c}, Double.parseDouble(inputs[k]));
                for (int k=0; k < nOut; k++)
                    labels.putScalar(new int[]{i,k,c}, Double.parseDouble(outputs[k]));
            }
        }

		return new DataSet(input,labels);
	}

	public int totalExamples() {
		return (fileStrings.length-1) / exampleLength - 1;
	}

	public int inputColumns() {
		return nIn;
	}

	public int totalOutcomes() {
		return nOut;
	}

	public void reset() {
        exampleStartOffsets.clear();
		int nMinibatchesPerEpoch = totalExamples();
        for( int i=0; i<=nMinibatchesPerEpoch; i++ ){
            exampleStartOffsets.add(i * exampleLength);
        }
        Collections.shuffle(exampleStartOffsets,rng);
	}

	public int batch() {
		return miniBatchSize;
	}

	public int cursor() {
		return totalExamples() - exampleStartOffsets.size();
	}

	public int numExamples() {
		return totalExamples();
	}

	public void setPreProcessor(DataSetPreProcessor preProcessor) {
		throw new UnsupportedOperationException("Not implemented");
	}

	@Override
	public List<String> getLabels() {
		throw new UnsupportedOperationException("Not implemented");
	}

	@Override
	public void remove() {
		throw new UnsupportedOperationException();
	}

}
