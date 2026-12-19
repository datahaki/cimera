// code by jph
package ch.alpine.cimera.mus;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.io.Import;

enum SequencesData {
  CHROMA("Chroma"),
  CHROMA_LH("ChromaLH"),
  //
  ;

  private final Tensor pieces = Tensors.empty();
  public final int v;

  SequencesData(String title) {
    int dim = -1;
    try {
      List<Path> list = Files.list(StaticHelper.SEQUENCES.resolve(title)).toList();
      for (Path file : list)
        pieces.append(Import.of(file));
      dim = Tensors.nonEmpty(pieces) ? pieces.ref(0).ref(0).length() : -1;
    } catch (Exception exception) {
      exception.printStackTrace();
    }
    v = dim;
  }

  public Tensor pieces() {
    return pieces.unmodifiable();
  }
}
