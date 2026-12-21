// The parts of the battery monitor's board that Renode does not have, or has with a difference that
// matters here: an INA226 measuring a recorded drive, the STM32F4 I2C controller it hangs on, and
// the timer that keeps Embassy's time.

using System;
using System.IO;

using Antmicro.Renode.Core;
using Antmicro.Renode.Core.Structure;
using Antmicro.Renode.Logging;
using Antmicro.Renode.Peripherals.Bus;
using Antmicro.Renode.Peripherals.Timers;
using Antmicro.Renode.Time;
using Antmicro.Renode.Utilities;

namespace Antmicro.Renode.Peripherals.I2C
{
    /// The STM32F4 I2C controller as a polling master: no interrupts, no DMA, no slave mode.
    ///
    /// Renode's own moves a byte in half a microsecond, where a 100 kHz bus takes 90. A driver that
    /// polls, as embassy-stm32's blocking one does, then asks for the stop too late, and every second
    /// transfer fails. This one has no byte timing: each byte waits for the driver.
    public class PolledI2C : SimpleContainer<II2CPeripheral>, IDoubleWordPeripheral, IKnownSize
    {
        public PolledI2C(IMachine machine) : base(machine)
        {
        }

        public override void Reset()
        {
            control1 = 0;
            control2 = 0;
            status1 = 0;
            state = State.Idle;
            child = null;
        }

        public uint ReadDoubleWord(long offset)
        {
            switch(offset)
            {
            case Control1:
                return control1;
            case Control2:
                return control2;
            case Data:
                return ReadData();
            case Status1:
                return status1;
            case Status2:
                // Reading SR2 after SR1 clears ADDR, and a read transfer then receives a byte.
                if((status1 & AddressSent) != 0)
                {
                    status1 &= ~AddressSent;
                    status1 |= state == State.Receiving ? ReceiveNotEmpty : TransmitEmpty;
                }
                return state == State.Idle ? 0 : Master | Busy;
            default:
                return 0;
            }
        }

        public void WriteDoubleWord(long offset, uint value)
        {
            switch(offset)
            {
            case Control1:
                // The hardware clears START and STOP once it has sent them.
                control1 = value & ~(Start | Stop);
                if((value & Stop) != 0)
                {
                    SendStop();
                }
                if((value & Start) != 0)
                {
                    Flush();
                    state = State.Addressing;
                    status1 = StartSent;
                }
                break;
            case Control2:
                control2 = value;
                break;
            case Data:
                WriteData((byte)value);
                break;
            case Status1:
                // Error flags are cleared by writing 0.
                status1 &= value | ~AcknowledgeFailure;
                break;
            }
        }

        public long Size => 0x400;

        private void WriteData(byte value)
        {
            if(state == State.Addressing)
            {
                status1 = 0;
                if(!TryGetByAddress(value >> 1, out child) || (child is INA226 sensor && !sensor.Connected))
                {
                    child = null;
                    status1 = AcknowledgeFailure;
                    return;
                }
                state = (value & 1) != 0 ? State.Receiving : State.Transmitting;
                status1 = AddressSent;
            }
            else if(state == State.Transmitting)
            {
                Array.Resize(ref written, written.Length + 1);
                written[written.Length - 1] = value;
                status1 |= TransmitEmpty | ByteFinished;
            }
        }

        private uint ReadData()
        {
            if(state != State.Receiving && state != State.ReceivingLast)
            {
                return 0;
            }
            var value = child.Read(1)[0];
            if(state == State.ReceivingLast)
            {
                child.FinishTransmission();
                state = State.Idle;
                status1 = 0;
            }
            return value;
        }

        private void SendStop()
        {
            if(state == State.Receiving)
            {
                // The stop goes out after one more byte.
                state = State.ReceivingLast;
                return;
            }
            Flush();
            child?.FinishTransmission();
            state = State.Idle;
            status1 &= AcknowledgeFailure;
        }

        /// Hands the bytes written so far to the peripheral.
        private void Flush()
        {
            if(written.Length > 0)
            {
                child?.Write(written);
                written = new byte[0];
            }
        }

        private uint control1;
        private uint control2;
        private uint status1;
        private State state;
        private II2CPeripheral child;
        private byte[] written = new byte[0];

        private const long Control1 = 0x00;
        private const long Control2 = 0x04;
        private const long Data = 0x10;
        private const long Status1 = 0x14;
        private const long Status2 = 0x18;
        private const uint Start = 1 << 8;
        private const uint Stop = 1 << 9;
        private const uint StartSent = 1 << 0;
        private const uint AddressSent = 1 << 1;
        private const uint ByteFinished = 1 << 2;
        private const uint ReceiveNotEmpty = 1 << 6;
        private const uint TransmitEmpty = 1 << 7;
        private const uint AcknowledgeFailure = 1 << 10;
        private const uint Master = 1 << 0;
        private const uint Busy = 1 << 1;

        private enum State
        {
            Idle,
            Addressing,
            Transmitting,
            Receiving,
            ReceivingLast,
        }
    }

    /// An INA226 whose battery follows a recorded drive, one sample a second from the moment it is
    /// first configured.
    public class INA226 : II2CPeripheral
    {
        public INA226(IMachine machine)
        {
            this.machine = machine;
        }

        /// A restart of the microcontroller leaves the sensor powered.
        public void Reset()
        {
        }

        /// Loads the drive: current, voltage and true state of charge as little-endian floats.
        public void Load(ReadFilePath path)
        {
            recording = File.ReadAllBytes(path);
        }

        /// Disconnects the sensor for the samples from `from` up to, not including, `to`.
        public void Silence(int from, int to)
        {
            silentFrom = from;
            silentTo = to;
        }

        public void Write(byte[] data)
        {
            pointer = data[0];
            high = true;
            if(pointer == Configuration && data.Length == 3)
            {
                configured = Now;
                started = started ?? configured;
                conversionsRead = 0;
                this.Log(LogLevel.Info, "configured with 0x{0:X2}{1:X2}", data[1], data[2]);
            }
        }

        public byte[] Read(int count = 1)
        {
            if(high)
            {
                latched = Register();
            }
            var value = (byte)(high ? latched >> 8 : latched);
            high = !high;
            return new[] { value };
        }

        public void FinishTransmission()
        {
            high = true;
        }

        /// Whether the sensor answers.
        public bool Connected
        {
            get
            {
                var sample = Sample(Now);
                return sample < silentFrom || sample >= silentTo;
            }
        }

        private ushort Register()
        {
            // Conversions finished since the last configuration, and when the latest one did.
            var conversions = (Now - configured) / ConversionPeriod;
            var measured = Sample(configured + conversions * ConversionPeriod);
            switch(pointer)
            {
            case ShuntVoltage:
                return Steps(Recorded(measured, 0) * ShuntResistance, 2.5e-6f);
            case BusVoltage:
                return Steps(Recorded(measured, 1), 1.25e-3f);
            case Alert:
                var ready = conversions > conversionsRead;
                conversionsRead = conversions;
                return (ushort)(ready ? 1 << 3 : 0);
            case Manufacturer:
                return 0x5449;
            case Die:
                return 0x2260;
            default:
                return 0;
            }
        }

        /// A voltage in the register's steps. In single precision, as the host's simulated sensor
        /// computes it, so that both round the same way.
        private static ushort Steps(float voltage, float step)
        {
            var steps = (float)(voltage / step);
            return (ushort)(short)Math.Round(steps, MidpointRounding.AwayFromZero);
        }

        /// The sample the battery is at: 0 for the first second, up to and including its end.
        private long Sample(long time)
        {
            return started.HasValue && time > started.Value ? (time - started.Value - 1) / 1000000 : 0;
        }

        private float Recorded(long sample, int field)
        {
            var last = recording.Length / SampleBytes - 1;
            return BitConverter.ToSingle(recording, (int)Math.Min(sample, last) * SampleBytes + 4 * field);
        }

        /// Virtual time, in microseconds.
        private long Now
        {
            get
            {
                // The CPU runs ahead of the machine's clock between synchronizations.
                if(machine.SystemBus.TryGetCurrentCPU(out var cpu))
                {
                    cpu.SyncTime();
                }
                return (long)machine.ElapsedVirtualTime.TimeElapsed.TotalMicroseconds;
            }
        }

        private readonly IMachine machine;
        private byte[] recording = new byte[SampleBytes];
        private int silentFrom;
        private int silentTo;
        private byte pointer;
        private bool high = true;
        private ushort latched;
        private long? started;
        private long configured;
        private long conversionsRead;

        private const byte Configuration = 0x00;
        private const byte ShuntVoltage = 0x01;
        private const byte BusVoltage = 0x02;
        private const byte Alert = 0x06;
        private const byte Manufacturer = 0xFE;
        private const byte Die = 0xFF;
        private const int SampleBytes = 12;
        private const float ShuntResistance = 0.010f;
        // 256 averages of two 1.1 ms conversions, in microseconds.
        private const long ConversionPeriod = 563200;
    }
}

namespace Antmicro.Renode.Peripherals.Timers
{
    /// TIM2 as Embassy's clock uses it: counting up over 16 bits, with two compare channels.
    ///
    /// Renode's own loses a compare event that falls on the same tick as another one's interrupt.
    /// Embassy's wake-up does that against its half-period mark, here after 4096 s. The hardware
    /// sets both flags, and so does this.
    [AllowedTranslations(AllowedTranslation.WordToDoubleWord)]
    public class ClockTimer : IDoubleWordPeripheral, IKnownSize
    {
        public ClockTimer(IMachine machine, ulong frequency)
        {
            this.machine = machine;
            // Each timer runs over one period of the counter, in cycles of the input clock. The
            // first reaches its limit when the counter overflows, the others when it matches. The
            // limit given here only bounds the values allowed: an update event sets the period.
            for(var i = 0; i < events.Length; i++)
            {
                var flag = 1u << i;
                events[i] = new LimitTimer(machine.ClockSource, frequency, this, "event" + i, limit: LongestPeriod,
                    direction: Direction.Ascending, enabled: false, eventEnabled: true);
                events[i].LimitReached += () =>
                {
                    status |= flag;
                    Update();
                };
            }
        }

        public GPIO IRQ { get; } = new GPIO();

        public long Size => 0x400;

        public void Reset()
        {
            control = 0;
            interruptEnable = 0;
            status = 0;
            prescaler = 0;
            Array.Clear(compare, 0, compare.Length);
            foreach(var timer in events)
            {
                timer.Reset();
            }
            Update();
        }

        public uint ReadDoubleWord(long offset)
        {
            switch(offset)
            {
            case Control:
                return control;
            case InterruptEnable:
                return interruptEnable;
            case Status:
                return status;
            case Counter:
                return (uint)(Cycles / (prescaler + 1));
            case Prescaler:
                return prescaler;
            case AutoReload:
                return 0xFFFF;
            case Compare1:
            case Compare2:
                return compare[(offset - Compare1) / 4];
            default:
                return 0;
            }
        }

        public void WriteDoubleWord(long offset, uint value)
        {
            var cycles = Cycles;
            switch(offset)
            {
            case Control:
                control = value;
                foreach(var timer in events)
                {
                    timer.Enabled = (value & 1) != 0;
                }
                break;
            case InterruptEnable:
                interruptEnable = value;
                break;
            case Status:
                // Flags are cleared by writing 0.
                status &= value;
                break;
            case EventGeneration:
                // An update event restarts the count, with the prescaler written before it.
                foreach(var timer in events)
                {
                    timer.Limit = Period;
                }
                SetCycles(0);
                break;
            case Counter:
                SetCycles((ulong)value * (prescaler + 1));
                break;
            case Prescaler:
                prescaler = value;
                break;
            case AutoReload:
                if(value != 0xFFFF)
                {
                    this.Log(LogLevel.Error, "only a full 16-bit period is modeled");
                }
                break;
            case Compare1:
            case Compare2:
                compare[(offset - Compare1) / 4] = value & 0xFFFF;
                SetCycles(cycles);
                break;
            }
            Update();
        }

        /// Puts the counter at `cycles`, and each compare channel as far from its match.
        private void SetCycles(ulong cycles)
        {
            events[0].Value = cycles;
            for(var i = 0; i < compare.Length; i++)
            {
                events[i + 1].Value = (cycles + Period - compare[i] * (prescaler + 1ul)) % Period;
            }
        }

        private void Update()
        {
            IRQ.Set((status & interruptEnable) != 0);
        }

        private ulong Cycles
        {
            get
            {
                if(machine.SystemBus.TryGetCurrentCPU(out var cpu))
                {
                    cpu.SyncTime();
                }
                return events[0].Value;
            }
        }

        private const ulong LongestPeriod = 0x100000000;

        private ulong Period => 0x10000ul * (prescaler + 1);

        private readonly IMachine machine;
        private readonly LimitTimer[] events = new LimitTimer[3];
        private readonly uint[] compare = new uint[2];
        private uint control;
        private uint interruptEnable;
        private uint status;
        private uint prescaler;

        private const long Control = 0x00;
        private const long InterruptEnable = 0x0C;
        private const long Status = 0x10;
        private const long EventGeneration = 0x14;
        private const long Counter = 0x24;
        private const long Prescaler = 0x28;
        private const long AutoReload = 0x2C;
        private const long Compare1 = 0x34;
        private const long Compare2 = 0x38;
    }
}
