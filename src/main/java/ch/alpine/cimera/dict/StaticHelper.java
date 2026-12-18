// code by jph
package ch.alpine.cimera.dict;

import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Predicate;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import ch.alpine.bridge.dict.Dict;
import ch.alpine.bridge.dict.DictCollection;
import ch.alpine.extern.HomeDirectory;
import ch.alpine.extern.Int;
import ch.alpine.extern.Integers;

enum StaticHelper {
  ;
  public static final Path ROOT = HomeDirectory.Database.resolve("freedict");
  /** letters sorted by frequency */
  public static final String PRIORITY = "ETAOINSHRDLCUMWFGYPBVKJXQZ".toLowerCase();

  /** @param filter for instance "eng-"
   * @param n vocabulary size (excluding separator char)
   * @return unsorted word list */
  public static List<String> wordlist(String filter, int n) {
    Integers.requirePositive(n);
    Pattern pattern = Pattern.compile("[" + PRIORITY.substring(0, n) + "]+");
    Predicate<String> predicate = pattern.asMatchPredicate();
    return DictCollection.of(ROOT) //
        .filter(filter) //
        .flatMap(Dict::keySet_stream) //
        .distinct() //
        .filter(predicate) //
        .collect(Collectors.toList());
  }

  public static Map<Integer, Integer> map(int n) {
    Map<Integer, Integer> map = new HashMap<>();
    String vocab = " " + PRIORITY.substring(0, n);
    Int myI = new Int();
    vocab.chars().forEach(c -> map.put(c, myI.getAndIncrement()));
    return map;
  }
}
