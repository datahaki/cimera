// code by jph
package ch.alpine.cimera.sto;

import java.awt.Container;
import java.awt.Font;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.IntFunction;
import java.util.stream.Collectors;

import javax.swing.JScrollPane;
import javax.swing.JTextArea;

import ch.alpine.bridge.pro.ManipulateProvider;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.io.StringScalar;

@ReflectionMarker
class StochasticTaskShow implements ManipulateProvider {
  public Integer seed = 0;
  public Font font = new Font(Font.MONOSPACED, Font.PLAIN, 20);
  public StochasticTask stochasticTask = StochasticTask.HALF_CAT_CHOICES_Q;
  public Integer length = 10;
  public Integer voc_size = 8;
  public Integer samples = 15;
  public Boolean useLetters = false;
  private JTextArea jTextArea = new JTextArea();
  private JScrollPane jScrollPane = new JScrollPane(jTextArea);

  public StochasticTaskShow() {
    jTextArea.setEditable(false);
  }

  @Override
  public Container getContainer() {
    TrainingData trainingData = stochasticTask.next(length, voc_size, new Random(seed), samples);
    Tensor xdata = trainingData.xdata();
    Tensor ydata = trainingData.ydata();
    List<String> text = new ArrayList<>();
    text.add("Training Data Examples:");
    IntFunction<Character> iuo = i -> (char) (65 + i);
    ScalarUnaryOperator suo = useLetters //
        ? s -> StringScalar.of("" + iuo.apply(s.number().intValue()))
        : s -> s;
    for (int c = 0; c < xdata.length(); ++c) {
      Tensor res = xdata.ref(c).maps(suo);
      if (useLetters)
        res.set(StringScalar.of("Q"), length - 1);
      text.add(res + " \u2192 " + ydata.ref(c).maps(suo));
    }
    String string = text.stream().collect(Collectors.joining("\n"));
    jTextArea.setFont(font);
    jTextArea.setText(string);
    return jScrollPane;
  }

  static void main() {
    new StochasticTaskShow().runStandalone();
  }
}
