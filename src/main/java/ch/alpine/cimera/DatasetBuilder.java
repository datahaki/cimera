// code by jph
package ch.alpine.cimera;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.stream.IntStream;

import ch.alpine.extern.Int;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Drop;
import ch.alpine.tensor.alg.Join;
import ch.alpine.tensor.alg.Rescale;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.io.MatrixForm;
import ch.alpine.tensor.io.StringTensor;
import ch.alpine.tensor.mat.MatrixQ;
import ch.alpine.tensor.pdf.CDF;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.c.EmpiricalDistribution;
import ch.alpine.tensor.qty.Quantity;
import ch.alpine.tensor.qty.Unit;
import ch.alpine.tensor.red.Quantile;
import ch.alpine.tensor.sca.Clips;

public class DatasetBuilder {
  public static DatasetBuilder of(Tensor matrix) {
    MatrixQ.require(matrix);
    String[] strings = matrix.get(0).stream().map(Tensor::toString).toArray(String[]::new);
    return new DatasetBuilder(strings, Drop.HEAD.of(matrix, 1));
  }

  private final String[] header;
  private final Tensor matrix;

  private DatasetBuilder(String[] header, Tensor matrix) {
    this.header = header;
    this.matrix = matrix;
  }

  public int columns() {
    return header.length;
  }

  public void setUnit(Enum<? extends ColumnMarker> e, Unit unit) {
    setUnit(e.ordinal(), unit);
  }

  public void setUnit(int col, Unit unit) {
    matrix.set(s -> Quantity.of((Scalar) s, unit), Tensor.ALL, col);
  }

  public int encode(Enum<? extends ColumnMarker> e) {
    return encode(e.ordinal());
  }

  public int encode(int col) {
    Int myI = new Int();
    Map<Tensor, Scalar> map = new HashMap<>();
    matrix.set( //
        label -> map.computeIfAbsent(label, _ -> RealScalar.of(myI.getAndIncrement())), //
        Tensor.ALL, col);
    return map.size();
  }

  public int distinctCount(Enum<? extends ColumnMarker> e) {
    return distinctCount(e.ordinal());
  }

  public int distinctCount(int col) {
    return (int) matrix.get(Tensor.ALL, col).stream().distinct().count();
  }

  public void histoEq(Enum<? extends ColumnMarker> e) {
    histoEq(e.ordinal());
  }

  public void histoEq(int col) {
    Distribution distribution = EmpiricalDistribution.of(matrix.get(Tensor.ALL, col));
    CDF cdf = CDF.of(distribution);
    matrix.set(cdf::p_lessThan, Tensor.ALL, col);
  }

  public Rescale rescale(Enum<? extends ColumnMarker> e) {
    return rescale(e.ordinal());
  }

  public Rescale rescale(int col) {
    Rescale rescale = new Rescale(matrix.get(Tensor.ALL, col));
    matrix.set(rescale.result(), Tensor.ALL, col);
    return rescale;
  }

  public void clipQuantile(int col, double p) {
    ScalarUnaryOperator suo = Quantile.of(matrix.get(Tensor.ALL, col));
    Scalar min = suo.apply(RealScalar.of(p));
    Scalar max = suo.apply(RealScalar.of(1 - p));
    matrix.set(Clips.interval(min, max), Tensor.ALL, col);
  }

  @SafeVarargs
  public final Tensor extract(Enum<? extends ColumnMarker>... es) {
    return extract(Arrays.stream(es).mapToInt(Enum::ordinal).toArray());
  }

  public Tensor extract(int... cols) {
    return Tensor.of(matrix.stream() //
        .map(row -> Tensor.of(IntStream.of(cols) //
            .mapToObj(row::Get), cols.length)), //
        matrix.length());
  }

  public Tensor extractRange(int i, int j) {
    return Tensor.of(matrix.stream() //
        .map(row -> Tensor.of(IntStream.range(i, j) //
            .mapToObj(row::Get), j - i)), //
        matrix.length());
  }

  public Tensor single(Enum<? extends ColumnMarker> e) {
    return single(e.ordinal());
  }

  public Tensor single(int col) {
    return matrix.get(Tensor.ALL, col);
  }

  @Override
  public String toString() {
    return MatrixForm.of(Join.of( //
        Tensors.of(StringTensor.vector(header)), //
        matrix));
  }
}
