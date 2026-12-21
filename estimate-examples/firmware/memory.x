/* Arm MPS2 AN386 (Cortex-M4F), as emulated by `qemu-system-arm -machine mps2-an386`: code in the
   4 MB ZBT SSRAM1 at 0, data in the 4 MB ZBT SSRAM2/3 at 0x2000_0000. A real part such as an
   STM32F4 has its flash at 0x0800_0000 and less RAM; only these two lines change. */
MEMORY
{
  FLASH : ORIGIN = 0x00000000, LENGTH = 4M
  RAM   : ORIGIN = 0x20000000, LENGTH = 4M
}
