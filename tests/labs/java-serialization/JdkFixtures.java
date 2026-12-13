import java.io.*;
import java.nio.file.*;

public class JdkFixtures {
    private interface Write {
        void write(ObjectOutputStream out) throws IOException;
    }

    private static void save(Path dir, String name, Write write) throws IOException {
        try (var out = new ObjectOutputStream(Files.newOutputStream(dir.resolve(name + ".ser")))) {
            write.write(out);
        }
    }

    static class Base implements Serializable {
        private static final long serialVersionUID = 1;
        short base = 0x1234;
    }

    static class Record extends Base {
        private static final long serialVersionUID = 2;
        int number = 0x01020304;
        Object link = this;
    }

    static class Custom implements Serializable {
        private static final long serialVersionUID = 3;
        int number = 0x01020304;
        transient int mode;

        Custom(int mode) { this.mode = mode; }

        private void writeObject(ObjectOutputStream out) throws IOException {
            if (mode == 0) out.defaultWriteObject();
            out.writeShort(0x1234);
            if (mode == 2) out.defaultWriteObject();
            out.writeObject("annotation");
        }
    }

    public static class External implements Externalizable {
        private static final long serialVersionUID = 4;
        public External() {}

        public void writeExternal(ObjectOutput out) throws IOException {
            out.writeInt(0x01020304);
            out.writeObject("external");
        }

        public void readExternal(ObjectInput in) {
            throw new UnsupportedOperationException("Writer fixture only");
        }
    }

    enum Choice { FIRST }

    public static void main(String[] args) throws IOException {
        var dir = Files.createDirectories(Path.of(args[0]));
        save(dir, "handles", out -> {
            var name = "sample";
            out.writeObject(name);
            out.writeObject(new int[] {1, 2});
            out.writeObject(name);
            out.reset();
            out.writeObject(name);
        });
        save(dir, "default-fields", out -> {
            out.writeObject(new Record());
            var array = new Object[1];
            array[0] = array;
            out.writeObject(array);
            out.writeObject(Choice.FIRST);
            out.writeObject(Choice.class);
        });
        save(dir, "strings-and-blocks", out -> {
            out.writeObject("A\0\u00e9\ud83d\ude00");
            out.writeObject("x".repeat(65535));
            out.writeObject("x".repeat(65536));
            out.write(new byte[1025]);
            out.writeObject(null);
        });
        for (int mode = 0; mode < 3; mode++) {
            int selected = mode;
            save(dir, "custom-" + mode, out -> {
                out.writeObject(new Custom(selected));
                out.writeObject("tail");
            });
        }
        for (int version = 1; version <= 2; version++) {
            int selected = version;
            save(dir, "external-v" + version, out -> {
                out.useProtocolVersion(selected);
                out.writeObject(new External());
                out.writeObject("tail");
            });
        }
    }
}
