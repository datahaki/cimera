// code by jph
package ch.alpine.cimera;

import java.awt.Container;
import java.util.Objects;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import javax.swing.JLabel;
import javax.swing.SwingConstants;

import ch.alpine.bridge.pro.ManipulateProvider;
import ch.alpine.bridge.ref.ann.FieldInitCollapsed;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.bridge.util.Fuse;

@ReflectionMarker
public abstract class BaseNetDemo implements ManipulateProvider {
  private final ExecutorService executorService = Executors.newSingleThreadExecutor();
  private NetTrainComponent netTrainComponent;
  // ---
  public transient Fuse retrain = Fuse.init();
  // public transient Fuse export = Fuse.init();
  public Integer seed = 0;
  public Integer _batch_size = 50;
  @FieldInitCollapsed
  public final OptParam optParam = new OptParam();

  protected abstract NetTrainComponent createNetTrainComponent();

  @Override
  public final Container getContainer() {
    if (retrain.getAndClear()) {
      if (Objects.isNull(netTrainComponent) || !netTrainComponent.isRunning()) {
        netTrainComponent = createNetTrainComponent();
        executorService.submit(() -> {
          try {
            netTrainComponent.runAsBatches(optParam, _batch_size);
            netTrainComponent.cancel();
          } catch (Exception exception) {
            exception.printStackTrace();
          }
        });
      } else {
        netTrainComponent.cancel();
      }
    }
    // if (export.getAndClear()) {
    // if (Objects.nonNull(netTrainComponent)) {
    //
    // }
    // }
    return Objects.isNull(netTrainComponent) //
        ? new JLabel("press button to start", SwingConstants.CENTER)
        : netTrainComponent;
  }

  @Override
  public final void windowClosed() {
    if (Objects.nonNull(netTrainComponent))
      netTrainComponent.cancel();
    executorService.shutdown();
  }
}
