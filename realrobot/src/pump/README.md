# IRS42 / LFP101ST 通信测试

`irs42_test.py` 面向 IRS42 一体式 485 总线型开环步进驱动器。它使用手册规定的 MODBUS-RTU 协议，默认参数为 `9600 8N1`，CRC16 按低字节在前发送。

## 先做只读诊断

在 PowerShell 中安装串口库并运行：

```powershell
py -3 -m pip install -r requirements.txt
py -3 .\irs42_test.py --port COM4 --slave 1 diagnose
```

如果 SW5 在 `ON`，改用 `--baud 115200`；也可以让脚本尝试手册列出的常用波特率：

```powershell
py -3 .\irs42_test.py --port COM4 --slave 1 --baud auto diagnose
```

正常诊断应能读到版本、节点、状态、速度、错误码、位置和通讯故障信息。默认地址为 1，但必须与 SW1--SW4 或已保存的节点设置一致。

## 短距离无软管测试

确认转轴、联轴器和周围物体没有障碍物后，执行一个默认约 `0.05` 圈、最高 `5 rpm` 的相对位置动作：

```powershell
py -3 .\irs42_test.py --port COM4 --slave 1 position --yes
```

脚本会读取当前细分值，临时设置低速位置参数，锁轴并启动动作，轮询状态/速度/错误/位置；结束或异常时会发送停止/急停、释放电机、清除启动命令，并恢复原来的运动参数。脚本不会写入 `0x0017` 保存参数寄存器，因此不会主动保存到 EEPROM。`--yes` 是非交互运行时的明确动作确认。

IRS42 是开环驱动器，没有编码器反馈。动作成功表示 Modbus 报文被接受、状态位经历了运动、内部位置计数到达目标且未出现报警；仍需现场目视确认电机轴确实转动。正脉冲对应的实际顺/逆方向还受驱动器初始方向设置和电机接线影响。

需要指定脉冲数时，例如：

```powershell
py -3 .\irs42_test.py --port COM4 --slave 1 position --pulses 300 --speed 5 --yes
```

默认安全限制为不超过 6000 脉冲和 0.25 圈；可通过 `--max-pulses`、`--max-revolutions` 显式调整。按 `Ctrl+C` 时脚本会尝试急停和释放；如果串口已断开，请立即切断驱动器电源。

## 持续速度运行

速度模式会以指定的有符号 rpm 持续运行，直到你按 `Ctrl+C`、在 Windows 控制台按 `q`，或驱动器报告故障。这里的速率是电机轴转速（rpm），不是未经标定的体积流量。例如正向 5 rpm：

```powershell
py -3 .\irs42_test.py --port COM4 --slave 1 speed --rpm 5 --yes
```

负数表示反向，例如 `--rpm -5`；也可以用 `continuous` 或 `run` 作为命令名。脚本写入速度模式参数和 `0x0037=1` 启动，并在启动后持续检查运动、报警、通讯故障和驱动器故障。人工退出时先发送正常停止（按减速时间停车），如果在 `--stop-timeout` 内仍在运动则升级为急停；故障或通讯异常则直接急停。随后脚本清除启动命令、释放电机并逐项恢复原运动参数。默认速度安全上限为 60 rpm；需要更高速度时必须显式设置 `--max-rpm`（驱动器允许范围为 -3000..3000 rpm）。`--start-speed`、`--accel-ms`、`--decel-ms` 可调整起速及加减速时间，`--startup-timeout` 用于限制启动后迟迟不运动的情况。

请用 `Ctrl+C` 或 Windows 控制台的 `q` 退出，不要直接强制结束进程；如果串口已断开或停止命令无响应，立即切断驱动器电源。

## 接线和排查

- 驱动器 7/9 脚是 `485-B`，8/10 脚是 `485-A`；USB-RS485 转换器的 A/B 标记若相反，整对交换。
- SW1--SW4 是地址（权重 1、2、4、8），SW5 `OFF` 为 9600、`ON` 为 115200，SW6 可接入 120 Ω 终端电阻。
- 驱动器必须使用 RS-485 半双工接口，不能接 RS-232；供电范围按手册为 DC 12--40 V。
- 诊断显示报警或没有响应时，先检查供电、A/B 极性、地址、波特率、USB 驱动和红色指示灯，再尝试 `--verbose` 查看原始帧。
- 没有软管时只做短、低速动作，不要长时间空转；确认机械运动正常后再接软管并逐步提高参数。


## ROS 2 定量加水节点

本目录同时是 `lfp101st_pump` ROS 2 Python 包，接口位于同级的 `src/pump_interfaces`。节点复用上述 IRS42 Modbus 实现，通过 `dispense_water` Action 执行有限位置动作：根据实际标定的 `ml_per_revolution` 将目标毫升数换算成电机脉冲。反馈体积是开环估计值，不是传感器或电子秤的测量值。

编译和加载环境：

```bash
cd /home/rvl/wmw_ws
source /opt/ros/humble/setup.bash
source .venv/bin/activate
colcon build --symlink-install --packages-up-to lfp101st_pump
source install/setup.bash
```

先编辑 `config/pump.yaml`。保持 `hardware_enabled: false` 完成编译和启动检查；使用真实软管、水路、吸程和扬程标定每转出水量并填写 `ml_per_revolution`；完成只读诊断、低速短动作和方向检查后，才设置 `hardware_enabled: true`。

启动节点：

```bash
ros2 launch lfp101st_pump pump.launch.py
```

例如请求以 20 rpm 加水 50 mL：

```bash
ros2 action send_goal /dispense_water pump_interfaces/action/DispenseWater "{volume_ml: 50.0, motor_rpm: 20.0}" --feedback
```

取消 Action 会触发停止和释放。也可以从另一终端请求急停：

```bash
ros2 service call /emergency_stop std_srvs/srv/Trigger "{}"
```

IRS42 是开环驱动器。内部脉冲计数正确不代表泵没有失步、管路没有空转或实际水量准确；正式定量应增加电子秤闭环，实体断电急停也必须独立保留。


## 现场确认的正向出水命令

现场测试已确认：当前电机接线与泵头安装下，`-60 rpm` 对应正常出水方向。这里的负号表示电机方向，`60` 是电机转速，不是 `60 mL/min`。

加载 Python 环境：

```bash
cd /home/rvl/wmw_ws
source .venv/bin/activate
```

以正向 `60 rpm` 连续出水：

```bash
python src/pump/irs42_test.py \
  --port /dev/serial/by-id/usb-FTDI_FT231X_USB_UART_DU0DH3B7-if00-port0 \
  --slave 1 \
  --baud 9600 \
  speed \
  --rpm -60 \
  --max-rpm 60 \
  --yes
```

按 `Ctrl+C` 请求正常减速停止。若通信异常且泵没有停止，应立即切断驱动器电源，不能只依赖软件停止。

按圈数短距离正向出水，例如转动 `0.05` 圈：

```bash
python src/pump/irs42_test.py \
  --port /dev/serial/by-id/usb-FTDI_FT231X_USB_UART_DU0DH3B7-if00-port0 \
  --slave 1 \
  --baud 9600 \
  position \
  --revolutions -0.05 \
  --speed 5 \
  --yes
```

用于流量标定时，应收集固定圈数排出的清水并称重：

```text
ml_per_revolution = 排出水的重量(g) / 电机转动圈数
```

清水在常温下可近似按 `1 g = 1 mL` 计算。使用实际软管、吸程、扬程完成标定后，将结果写入 `config/pump.yaml` 的 `ml_per_revolution`，并将 `direction` 设置为 `-1`。
