// code by jph
package ch.alpine.cimera.sat;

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
class AttentionTaskShow implements ManipulateProvider {
  public Integer seed = 0;
  public Font font = new Font(Font.MONOSPACED, Font.PLAIN, 20);
  public AttentionTask attentionTask = AttentionTask.ASSOCIATION;
  public Integer length = 10;
  public Integer voc_size = 8;
  public Integer samples = 15;
  public Boolean useLetters = false;
  private JTextArea jTextArea = new JTextArea();
  private JScrollPane jScrollPane = new JScrollPane(jTextArea);

  public AttentionTaskShow() {
    jTextArea.setEditable(false);
  }

  @Override
  public Container getContainer() {
    TrainingData trainingData = attentionTask.next(length, voc_size, new Random(seed), samples);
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
        res.set(StringScalar.of("Q"), attentionTask.queryIndex(length));
      text.add(res + " \u2192 " + ydata.ref(c).maps(attentionTask.isSameType() ? suo : s -> s));
    }
    String string = text.stream().collect(Collectors.joining("\n"));
    jTextArea.setFont(font);
    jTextArea.setText(string);
    return jScrollPane;
  }

  static void main() {
    new AttentionTaskShow().runStandalone();
  }
}
