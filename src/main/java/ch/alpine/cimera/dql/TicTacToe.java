package ch.alpine.cimera.dql;

import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.ArrayReshape;
import ch.alpine.tensor.alg.VectorQ;
import ch.alpine.tensor.num.Boole;

/** For Tic-Tac-Toe, I recommend a fully connected network with two hidden layers, each containing 32–64 neurons.
 * I'd start with a network of just 9 → 64 → 64 → 9. */
class TicTacToe {
  public static class Board {
    public static final Tensor ONES = Tensors.vector(1, 1, 1);
    final Tensor board;
    final Tensor array;

    public Board(Tensor board) {
      VectorQ.requireLength(board, 9);
      this.board = board;
      array = ArrayReshape.of(board, 3, 3);
    }

    public Tensor free() {
      return board.maps(s -> Boole.of(Scalars.isZero(s)));
    }

    public Tensor flip() {
      return board.negate();
    }

    public boolean isTerminal() {
      boolean done = false;
      for (int i = 0; i < 3; ++i) {
        done |= array.ref(i).equals(ONES);
        done |= array.get(Tensor.ALL, i).equals(ONES);
      }
      done |= Tensors.of(array.Get(0, 0), array.Get(1, 1), array.Get(2, 2)).equals(ONES);
      done |= Tensors.of(array.Get(2, 0), array.Get(1, 1), array.Get(0, 2)).equals(ONES);
      return done;
    }
  }

  static void main() {
  }
}
