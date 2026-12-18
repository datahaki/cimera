// code by jph
package ch.alpine.cimera.dict;

import java.awt.Container;
import java.awt.Font;
import java.awt.Point;
import java.util.Collections;
import java.util.List;
import java.util.stream.Collectors;

import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.JViewport;

import ch.alpine.bridge.pro.ManipulateProvider;
import ch.alpine.bridge.ref.ann.FieldClip;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.extern.Cache;

@ReflectionMarker
class TextCorpusDemo implements ManipulateProvider {
  public Font font = new Font(Font.DIALOG, Font.PLAIN, 14);
  public String filter = "eng-";
  @FieldClip(min = "1", max = "26")
  public Integer chars = 5;

  // ---
  record Keys(String filter, Integer chars) {
  }

  private final Cache<Keys, String> cache = Cache.of(this::compute, 10);
  private final JTextArea jTextArea = new JTextArea();
  private final JScrollPane jScrollPane = new JScrollPane(jTextArea);

  public TextCorpusDemo() {
    jTextArea.setLineWrap(true);
    jTextArea.setWrapStyleWord(true);
    jTextArea.setEditable(false);
  }

  private String compute(Keys keys) {
    List<String> list = StaticHelper.wordlist(filter, chars);
    Collections.shuffle(list);
    return list.stream().collect(Collectors.joining(" "));
  }

  @Override
  public Container getContainer() {
    jTextArea.setFont(font);
    jTextArea.setText(cache.apply(new Keys(filter, chars)));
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
    new TextCorpusDemo().runStandalone();
  }
}
