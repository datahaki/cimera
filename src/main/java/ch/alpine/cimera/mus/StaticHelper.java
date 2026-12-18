// code by jph
package ch.alpine.cimera.mus;

import java.nio.file.Path;

import ch.alpine.extern.HomeDirectory;

enum StaticHelper {
  ;
  public static final Path SEQUENCES = HomeDirectory.Database.resolve("Sequences");
}
