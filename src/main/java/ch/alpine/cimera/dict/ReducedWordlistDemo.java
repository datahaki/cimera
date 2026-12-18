// code by jph
package ch.alpine.cimera.dict;

import java.awt.Container;
import java.awt.Font;
import java.awt.Point;
import java.util.List;
import java.util.stream.Collectors;

import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.JViewport;

import ch.alpine.bridge.pro.ManipulateProvider;
import ch.alpine.bridge.ref.ann.FieldClip;
import ch.alpine.bridge.ref.ann.ReflectionMarker;

@ReflectionMarker
class ReducedWordlistDemo implements ManipulateProvider {
  public Font font = new Font(Font.DIALOG, Font.PLAIN, 14);
  public String filter = "eng-";
  @FieldClip(min = "1", max = "26")
  public Integer chars = 5;
  // ---
  private final JTextArea jTextArea = new JTextArea();
  private final JScrollPane jScrollPane = new JScrollPane(jTextArea);

  @Override
  public Container getContainer() {
    List<String> list = StaticHelper.wordlist(filter, chars);
    String string = list.stream().collect(Collectors.joining("\n"));
    jTextArea.setFont(font);
    jTextArea.setText(string);
    jTextArea.setCaretPosition(0);
    JViewport jViewport = jScrollPane.getViewport();
    jViewport.setViewPosition(new Point(0, 0));
    // chatgpt:
    // "Whenever the contents of a JScrollPane change size
    // then call revalidate() on the viewport view."
    jViewport.revalidate();
    return jScrollPane;
  }

  static void main() {
    new ReducedWordlistDemo().runStandalone();
  }
}
