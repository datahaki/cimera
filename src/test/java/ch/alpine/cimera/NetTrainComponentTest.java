// code by jph
package ch.alpine.cimera;

import java.util.stream.Stream;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

import ch.alpine.bridge.cgr.InstanceDiscovery;
import ch.alpine.bridge.cgr.InstanceRecord;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.mod.NetModels;

/* point_wise
 * sequential */
class NetTrainComponentTest {
  @TestFactory
  Stream<DynamicTest> batch() throws Exception {
    return InstanceDiscovery.of(getClass().getPackageName(), BaseNetDemo.class).stream() //
        .map(instanceRecord -> DynamicTest.dynamicTest(instanceRecord.toString(), //
            () -> accept(instanceRecord)));
  }

  private static void accept(InstanceRecord<BaseNetDemo> instanceRecord) {
    BaseNetDemo baseNetDemo = instanceRecord.supplier().get();
    NetTrainComponent netTrainComponent = baseNetDemo.createNetTrainComponent();
    netTrainComponent.setSize(200, 200);
    NetModelData netTrainDataBatch = netTrainComponent.createNetModelData();
    NetModel netModel = netTrainDataBatch.netModel();
    NetModels.toString(netModel);
  }
}
