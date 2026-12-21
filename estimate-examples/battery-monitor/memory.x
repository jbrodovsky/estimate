/* STM32F446RE, as on the Nucleo-F446RE: 512 KB of flash and 128 KB of RAM. For another chip, take
   the two origins and lengths from its reference manual. */
MEMORY
{
  FLASH : ORIGIN = 0x08000000, LENGTH = 512K
  RAM   : ORIGIN = 0x20000000, LENGTH = 128K
}
