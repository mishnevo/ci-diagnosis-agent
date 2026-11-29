package study;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertEquals;

class RefundPolicyTest {
    private final RefundPolicy policy = new RefundPolicy();

    @Test void negative() { assertEquals(0, policy.refundable(-1)); }
    @Test void belowCap() { assertEquals(42, policy.refundable(42)); }
    @Test void atCap() { assertEquals(100, policy.refundable(100)); }
    @Test void aboveCap() { assertEquals(100, policy.refundable(101)); }
}
