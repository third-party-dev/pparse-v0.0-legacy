# Java serialization fixtures

These writers generate controlled streams without deserializing any input.
`observations.json` records the byte ranges, digests and selected token checks
from the Phase B investigation. Ranges are half-open and relative to the
uncompressed stream, except for the gzip fixture's file size and digest.

Run from this directory with an absolute scratch directory and a JDK (verified
with OpenJDK 26.0.2). This keeps generated class files and samples outside the
repository.

```sh
scratch=$(mktemp -d)
javac -d "$scratch" JdkFixtures.java
java -cp "$scratch" JdkFixtures "$scratch/samples"
```

For the Weka fixtures, put the public Maven Central artifacts
`nz.ac.waikato.cms.weka:weka-stable:3.8.6` and
`nz.ac.waikato.cms.weka.thirdparty:bounce:0.18` in the same scratch directory.
The training data is defined in the writer.

```sh
classpath="$scratch:$scratch/weka-stable-3.8.6.jar:$scratch/bounce-0.18.jar"
javac -d "$scratch" -cp "$classpath" WekaFixtures.java
WEKA_HOME="$scratch/weka-home" java -Dweka.core.loadPackages=false \
    -cp "$classpath" WekaFixtures "$scratch/samples"
```

The two-root model starts with the exact bytes of `j48-only.model`. Its second
root starts at that file's length. The gzip file expands byte for byte to the
two-root model. The V1 external and custom-class root ends in the observations
use the known fixture-writer layouts. A generic parser needs to stop at the
unsupported slot because those boundaries cannot be inferred from framing.
