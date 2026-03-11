/*!
 *****************************************************************************
 @file:    UrineOutput.h
 @brief:   4-wire bioimpedance spectroscopy for urine output monitoring.
 -----------------------------------------------------------------------------

 Measurement approach:
   This example uses a 4-electrode (tetrapolar) configuration with inline
   RCAL drift compensation. Each measurement trigger produces 3 DFT results:

   DFT 1 - RCAL Reference: Switch matrix routes excitation through the on-chip
           RCAL resistor. The DFT captures the HSTIA output, giving a reference
           measurement whose magnitude is proportional to (V_exc / RCAL) * RTIA.
           This is used at startup to pre-calibrate RTIA via AD5940_HSRtiaCal,
           and at runtime as a drift correction factor.

   DFT 2 - Tissue Current: Switch matrix routes excitation through the tissue
           (CE0 drive, AIN1 return). The HSTIA output gives a DFT proportional
           to the current flowing through the tissue: (V_exc / Z_total) * RTIA.

   DFT 3 - Tissue Voltage: Same switch matrix as DFT 2 (current still flowing),
           but the ADC mux is changed to AIN3-AIN2 to directly sense the voltage
           across the inner electrode pair.

   Impedance is computed as:
     Z_mag   = (VoltMag / CurrMag) * RtiaCurrValue[0]
     Z_phase = VoltPhase - CurrPhase + RtiaCurrValue[1]

   where RtiaCurrValue is the pre-calibrated RTIA for the current sweep point.
   The inline RCAL DFT provides drift monitoring and correction capability.

 Electrode mapping:
   CE0  = excitation drive electrode
   AIN1 = current return electrode
   AIN3 = voltage sense (+)
   AIN2 = voltage sense (-)

 Frequency sweep: 10 kHz to 100 kHz, 100 points, logarithmic spacing.
 Frequency-adaptive AFE via AppUrineCheckFreq (based on AppIMPCheckFreq).

Copyright (c) 2017-2019 Analog Devices, Inc. All Rights Reserved.

This software is proprietary to Analog Devices, Inc. and its licensors.
By using this software you agree to the terms of the associated
Analog Devices Software License Agreement.

*****************************************************************************/
#ifndef _URINEOUTPUT_H_
#define _URINEOUTPUT_H_
#include "ad5940.h"
#include <stdio.h>
#include "string.h"
#include "math.h"

#define MAXSWEEP_POINTS   100   /* Buffer size for RTIA calibration table */

/**
   FIFO frame synchronization using RCAL as a sync signal.

   The fundamental problem: the AD5940 sequencer has no "wait until DFT done"
   command. It can only SEQ_WAIT(N) a fixed clock count. If N is too small,
   a DFT result is lost and the 6-word FIFO framing is permanently broken.

   Solution: RCAL measures a fixed 10kOhm resistor, so its DFT magnitude is
   nearly constant across all measurements. If the first word-pair in a 6-word
   frame doesn't look like RCAL (magnitude deviates >50% from the running
   average), the frame is misaligned. Flush the FIFO, skip one measurement,
   and resync. The system self-heals within one measurement cycle.
*/
typedef struct
{
  /* Per-measurement debug snapshot (updated every ISR call) */
  uint32_t last_fifo_count;    /* Raw FIFO word count before aligned read */
  uint32_t last_residual;      /* Residual words flushed after read */
  float    last_rcal_mag;      /* RCAL DFT magnitude of last measurement */
  int32_t  last_rcal_real;     /* Raw RCAL DFT real component */
  int32_t  last_rcal_imag;     /* Raw RCAL DFT imaginary component */
  /* Raw Current and Voltage DFT values (after 18-bit sign extension) */
  int32_t  last_curr_real;     /* Raw Current DFT real (HSTIA path) */
  int32_t  last_curr_imag;     /* Raw Current DFT imaginary */
  int32_t  last_volt_real;     /* Raw Voltage DFT real (AIN3-AIN2 path) */
  int32_t  last_volt_imag;     /* Raw Voltage DFT imaginary */
  /* RTIA calibration values used for this measurement */
  float    last_rtia_mag;      /* RTIA magnitude in ohm */
  float    last_rtia_phase;    /* RTIA phase in radians */
  uint32_t last_sweep_index;   /* Sweep index used for RTIA lookup */
  /* Lifetime counters */
  uint32_t total_resyncs;      /* FIFO flush/resync count */
  uint32_t total_overflows;    /* FIFO overflow count */
  uint32_t total_measurements; /* Total measurements processed */
} MeasSync_Type;

/*
  Note: this example uses SEQID_0 as measurement sequence, SEQID_1 as init sequence.
  SEQID_3 is used for calibration.
*/

typedef struct
{
/* Common configurations for all kinds of Application. */
  BoolFlag bParaChanged;        /* Indicate to generate sequence again. Auto cleared by AppUrineInit */
  uint32_t SeqStartAddr;        /* Initialization sequence start address in SRAM of AD5940 */
  uint32_t MaxSeqLen;           /* Limit the maximum sequence */
  uint32_t SeqStartAddrCal;     /* Calibration sequence start address in SRAM of AD5940 */
  uint32_t MaxSeqLenCal;
  uint32_t SeqWaitAddr[3];      /* 3 entries: one per DFT (RCAL, Current, Voltage) */
/* Application related parameters */
  float UrineODR;               /* Output data rate in Hz */
  int32_t NumOfData;            /* -1 = continuous, otherwise stops after NumOfData measurements */
  float WuptClkFreq;            /* Wakeup Timer clock frequency in Hz, typically 32kHz */
  float SysClkFreq;             /* System clock frequency */
  float AdcClkFreq;             /* ADC clock frequency */
  float RcalVal;                /* RCAL value in Ohm */
  /* Switch Configuration */
  uint32_t DswitchSel;
  uint32_t PswitchSel;
  uint32_t NswitchSel;
  uint32_t TswitchSel;
  uint32_t PwrMod;              /* Power mode: AFEPWR_LP or AFEPWR_HP */
  uint32_t HstiaRtiaSel;        /* HSTIA RTIA selection */
  uint32_t CtiaSel;             /* CTIA in pF unit */
  /* DAC Configuration */
  uint32_t ExcitBufGain;        /* EXCITBUFGAIN_2 or EXCITBUFGAIN_0P25 */
  uint32_t HsDacGain;           /* HSDACGAIN_1 or HSDACGAIN_0P2 */
  uint32_t HsDacUpdateRate;     /* DAC update rate divider (7 to 255) */
  float DacVoltPP;              /* DAC output voltage in mV peak-to-peak. Max 800mVpp */
  float BiasVolt;               /* DC bias voltage in mV. 0 = no bias */
  /* Excitation */
  float SinFreq;                /* Frequency of excitation signal (fallback if sweep disabled) */
  uint32_t DftNum;              /* DFT number */
  uint32_t DftSrc;              /* DFT source */
  BoolFlag HanWinEn;            /* Enable Hanning window */
  /* ADC Configuration */
  uint32_t AdcPgaGain;          /* PGA gain */
  uint8_t ADCSinc3Osr;          /* SINC3 OSR */
  uint8_t ADCSinc2Osr;          /* SINC2 OSR */
  uint8_t ADCAvgNum;            /* ADC averaging number */
  /* Sweep Function Control */
  SoftSweepCfg_Type SweepCfg;
  uint32_t FifoThresh;          /* FIFO threshold. Should be N*6 (3 DFTs x 2 words each) */
/* Private variables for internal usage */
  float SweepCurrFreq;
  float SweepNextFreq;
  float FreqofData;             /* The frequency of latest data sampled */
  BoolFlag UrineInited;         /* Application initialized flag */
  SEQInfo_Type InitSeqInfo;
  SEQInfo_Type MeasureSeqInfo;
  BoolFlag StopRequired;        /* After FIFO is ready, stop the measurement sequence */
  uint32_t FifoDataCount;       /* Count how many impedance measurements have been done */
  uint32_t SweepNum;            /* Tracks current sweep number */
  /* RTIA calibration data */
  float RtiaCalTable[MAXSWEEP_POINTS][2];   /* [magnitude, phase] per sweep point */
  float RtiaCurrValue[2];                   /* Current sweep point RTIA [magnitude, phase] */
  /* FIFO frame synchronization */
  MeasSync_Type Sync;
/* End */
} AppUrineCfg_Type;

#define URINECTRL_START        0
#define URINECTRL_STOPNOW      1
#define URINECTRL_STOPSYNC     2
#define URINECTRL_GETFREQ      3   /* Get current frequency of returned data from ISR */
#define URINECTRL_SHUTDOWN     4   /* Turn off everything and put AFE to hibernate mode */

int32_t AppUrineGetCfg(void *pCfg);
int32_t AppUrineInit(uint32_t *pBuffer, uint32_t BufferSize);
int32_t AppUrineISR(void *pBuff, uint32_t *pCount);
int32_t AppUrineCtrl(uint32_t Command, void *pPara);
AD5940Err AppUrineCheckFreq(float freq);

#endif
