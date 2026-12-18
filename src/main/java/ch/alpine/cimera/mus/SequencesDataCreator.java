// code by jph
package ch.alpine.cimera.mus;

import java.util.List;
import java.util.random.RandomGenerator;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.TrainingDataCreator;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.CategoricalDistribution;

@ReflectionMarker
class SequencesDataCreator implements TrainingDataCreator {
  public SequencesData sequencesData = SequencesData.CHROMA;
  public Integer samples = 200;
  public Integer length = 7;

  @Override
  public TrainingData createTrainingData(RandomGenerator randomGenerator) {
    Tensor pieces = sequencesData.pieces();
    int needed = length + 1;
    Tensor unscaledPdf = unscaledPdf();
    Distribution distribution = CategoricalDistribution.fromUnscaledPDF(unscaledPdf);
    Tensor xdata = Tensors.reserve(samples);
    Tensor ydata = Tensors.reserve(samples);
    for (int s = 0; s < samples; ++s) {
      Scalar index = RandomVariate.of(distribution, randomGenerator);
      int i = Scalars.intValueExact(index);
      Tensor ref = pieces.ref(i);
      int beg = randomGenerator.nextInt(ref.length() - needed);
      Tensor x = ref.block(List.of(beg), List.of(length));
      Tensor y = ref.ref(beg + length);
      xdata.append(x);
      ydata.append(y);
    }
    return new TrainingData(xdata, ydata);
  }

  Tensor unscaledPdf() {
    Tensor pieces = sequencesData.pieces();
    int needed = length + 1;
    return Tensor.of(pieces.stream() //
        .mapToInt(Tensor::length) //
        .map(i -> i - needed) //
        .map(i -> Math.max(0, i)) //
        .mapToObj(RealScalar::of), //
        pieces.length());
  }
}
