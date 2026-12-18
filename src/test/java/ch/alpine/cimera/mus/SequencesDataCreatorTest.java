// code by jph
package ch.alpine.cimera.mus;

import java.util.List;
import java.util.Random;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import ch.alpine.cicada.run.TrainingData;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.chq.ExactTensorQ;
import ch.alpine.tensor.io.MatrixForm;

class SequencesDataCreatorTest {
  @ParameterizedTest
  @EnumSource
  void test(SequencesData sequencesData) {
    SequencesDataCreator sequencesDataCreator = new SequencesDataCreator();
    Tensor unscaledPdf = sequencesDataCreator.unscaledPdf();
    ExactTensorQ.require(unscaledPdf);
    sequencesDataCreator.sequencesData = sequencesData;
    TrainingData trainingData = sequencesDataCreator.createTrainingData(new Random());
    List<Integer> xdims = Dimensions.of(trainingData.xdata());
    IO.println(xdims);
    List<Integer> ydims = Dimensions.of(trainingData.ydata());
    IO.println(ydims);
    int i = 0;
    IO.println("X=");
    IO.println(MatrixForm.of(trainingData.xdata().ref(i)));
    IO.println("---");
    IO.println("T=");
    IO.println(MatrixForm.of(Tensors.of(trainingData.ydata().ref(i))));
  }
}
