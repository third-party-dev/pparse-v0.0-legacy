import java.io.*;
import java.nio.file.*;
import java.util.zip.GZIPOutputStream;
import weka.classifiers.trees.J48;
import weka.core.Instances;
import weka.core.SerializationHelper;

public class WekaFixtures {
    public static void main(String[] args) throws Exception {
        var dir = Files.createDirectories(Path.of(args[0]));
        var data = new Instances(new StringReader("""
            @relation tiny
            @attribute feature numeric
            @attribute class {left,right}
            @data
            0,left
            1,left
            2,left
            3,left
            10,right
            11,right
            12,right
            13,right
            """));
        data.setClassIndex(1);
        var model = new J48();
        model.buildClassifier(data);
        var header = new Instances(data, 0);
        SerializationHelper.write(dir.resolve("j48-only.model").toString(), model);
        SerializationHelper.writeAll(dir.resolve("j48.model").toString(), new Object[]{model, header});
        SerializationHelper.write(dir.resolve("tiny.bsi").toString(), data);
        try (var out = new GZIPOutputStream(Files.newOutputStream(dir.resolve("j48.model.gz")))) {
            Files.copy(dir.resolve("j48.model"), out);
        }
    }
}
