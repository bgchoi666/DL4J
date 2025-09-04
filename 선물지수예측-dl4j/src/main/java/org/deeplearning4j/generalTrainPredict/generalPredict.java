package org.deeplearning4j.generalTrainPredict;

import org.apache.commons.io.FileUtils;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.*;
import java.nio.charset.Charset;
import java.nio.file.Files;
import java.sql.Timestamp;
import java.util.List;
import java.util.Random;

/**
 * Created by LG on 16. 7. 22.
 * 앞서  선물지수예측.txt 파일로 train 된 network으로 익일 선물지수의 등락을 예측
 */
public class generalPredict {
    private static String inFile = new allParameters().inFile;
    private static String reFile = new allParameters().reFile;
    private static String confFile = new allParameters().confFile;
    private static String paraFile = new allParameters().paraFile;
    private static int nIn = new allParameters().nIn;
    private static int nOut = new allParameters().nOut;
    private static int nStepsToSample = new allParameters().nStepsToSample;
    private static int exampleLength = new allParameters().exampleLength;

    public static void main( String[] args ) throws Exception {
        String generationInitialization = null;		//Optional character initialization; a random character is used if null

        Random rng = new Random(12345);

        //Load file and convert contents to a char[]
        List<String> lines = Files.readAllLines(new File(inFile).toPath(),Charset.forName("UTF-8"));

        //네트워크 Configuration 로딩
        MultiLayerConfiguration confFromJson = MultiLayerConfiguration.fromJson(FileUtils.readFileToString(new File(confFile)));

        //네트워크 파라메터 로딩
        INDArray newParams;
        try(DataInputStream dis = new DataInputStream(new FileInputStream(paraFile))){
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
            BufferedWriter out = new BufferedWriter(new FileWriter(reFile, true));
            out.write("실험일시: " + new Timestamp(System.currentTimeMillis()));out.newLine();
            int startIdx = ((lines.size()-1)/exampleLength )*exampleLength;
            for (int n=startIdx;n<lines.size()-nStepsToSample;n++) {
                String[] fileStrings = new String[nStepsToSample];
                lines.subList(n, n+nStepsToSample).toArray(fileStrings);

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
    private static String predictFromNetwork(String initialization, MultiLayerNetwork net, Random rng, String[] testLines){

        //Create input for initialization
        INDArray initializationInput = Nd4j.zeros(1, nIn, nStepsToSample);

        String inputs;;
        String out = "";

        for(int i = 0; i<nStepsToSample; i++ ){

                inputs = testLines[i];
                String[] input = inputs.split("\t");
                for(int k =1;k<=nIn;k++) {
                    initializationInput.putScalar(new int[]{0, k - 1, i}, Double.parseDouble(input[k]));
                }

                if (i == 19) {
                    out = input[0].toString() + "  \t";
                    for (int s=1;s<=nOut;s++) out += input[nIn+s] + " \t";
                }
        }

        //predict form a given data
        net.rnnClearPreviousState();
        INDArray output = net.rnnTimeStep(initializationInput);
        output = output.tensorAlongDimension(output.size(2)-1,1,0);	//Gets the last time step output

        for (int s=0;s<nOut;s++) out += new Double(output.getDouble(0,s)).toString();

        return out;
    }

}
