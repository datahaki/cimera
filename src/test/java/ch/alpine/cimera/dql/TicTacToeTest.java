package ch.alpine.cimera.dql;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import ch.alpine.cimera.dql.TicTacToe.Board;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.ConstantArray;

class TicTacToeTest {
  @Test
  void test() {
    Board board = new Board(Tensors.vector(0, 0, 0, 0, 0, 0, 0, 0, 0));
    Tensor free = board.free();
    assertEquals(free, ConstantArray.of(RealScalar.ONE, 9));
    assertFalse(board.isTerminal());
  }

  @Test
  void testD() {
    Board board = new Board(Tensors.vector(1, 0, 0, 0, 1, 0, 0, 0, 1));
    Tensor free = board.free();
    assertEquals(free, Tensors.vector(0, 1, 1, 1, 0, 1, 1, 1, 0));
    assertTrue(board.isTerminal());
  }
}
