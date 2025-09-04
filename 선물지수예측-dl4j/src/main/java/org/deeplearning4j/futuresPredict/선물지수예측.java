package org.deeplearning4j.futuresPredict;

import io.dropwizard.validation.MaxSize;
import org.apache.commons.io.FileUtils;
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
import org.nd4j.linalg.lossfunctions.LossFunctions;

import java.io.*;
import java.net.URL;
import java.nio.charset.Charset;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.sql.Timestamp;
import java.util.List;
import java.util.Random;

/**
 * Created by LG on 16. 7. 22.
 * 앞서  선물지수예측.txt 파일로 train 된 network으로 익일 선물지수의 등락을 예측
 */
public class 선물지수예측 {
    public static void main( String[] args ) throws Exception {
        String generationInitialization = null;		//Optional character initialization; a random character is used if null

        Random rng = new Random(12345);

        int nOut = 1;
        int nIn = 54;


        //Load file and convert contents to a char[]
        List<String> lines = Files.readAllLines(new File("D://data/선물지수예측.txt").toPath(),Charset.forName("UTF-8"));


        //네트워크 Configuration 로딩
        MultiLayerConfiguration confFromJson = MultiLayerConfiguration.fromJson(FileUtils.readFileToString(new File("D://data/conf.json")));

        //네트워크 파라메터 로딩
        INDArray newParams;
        try(DataInputStream dis = new DataInputStream(new FileInputStream("D://data/coefficients.bin"))){
            newParams = Nd4j.read(dis);
        }

        //저장된 정보로 네트워크 생성
        MultiLayerNetwork savedNetwork = new MultiLayerNetwork(confFromJson);
        savedNetwork.init();
        savedNetwork.setParameters(newParams);

        //saved network test
        System.out.println("From Saved Network, Predict");

        try {
            ////////////////////////////////////////////////////////////////
            BufferedWriter out = new BufferedWriter(new FileWriter("D://data/선물지수예측-result.txt", true));
            out.write("실험일시: " + new Timestamp(System.currentTimeMillis()));out.newLine();
            for (int n=90;n>0;n--) {
                //lines에서 끝에서 100개전의 line부터 시작하여 맨 끝 line까지 하나씩 predict
                int maxSize = lines.size()-n+1;
                String[] fileStrings = new String[maxSize];
                lines.subList(0, maxSize).toArray(fileStrings);

                String predict = predictFromNetwork(generationInitialization, savedNetwork, rng, fileStrings);

                System.out.println(predict);
                out.write(predict);
                out.newLine();
            }
            out.close();
            ////////////////////////////////////////////////////////////////
        } catch (IOException e) {
            System.err.println(e); // 에러가 있다면 메시지 출력
            System.exit(1);
        }

        System.out.println("end time: "  + new Timestamp(System.currentTimeMillis()));
    }


    /** Generate a prediction for next day  선뭄지수 등락  */
    private static String predictFromNetwork(String initialization, MultiLayerNetwork net, Random rng, String[] allLines){

        //Create input for initialization
        INDArray initializationInput = Nd4j.zeros(1, 54, 20);

        String inputs;;
        String out = "";
        int startIndex = allLines.length - 20;

        for(int i = 0; i<20; i++ ){

                inputs = allLines[i+startIndex];
                String[] input = inputs.split("\t");
                for(int k =1;k<55;k++) {
                    initializationInput.putScalar(new int[]{0, k - 1, i}, Double.parseDouble(input[k]));
                }

                if (i == 19) {
                    out = input[0].toString() + "  \t";
                    if(input.length > 55) out += input[55] + " \t";
                }
        }

        //predict form a given data
        net.rnnClearPreviousState();
        INDArray output = net.rnnTimeStep(initializationInput);
        output = output.tensorAlongDimension(output.size(2)-1,1,0);	//Gets the last time step output

        out += new Double(output.getDouble(0,0)).toString();

        return out;
    }

}
