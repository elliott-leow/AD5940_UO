/*

Copyright (c) 2017-2019 Analog Devices, Inc. All Rights Reserved.

This software is proprietary to Analog Devices, Inc. and its licensors.
By using this software you agree to the terms of the associated
Analog Devices Software License Agreement.

*/

#include "stdio.h"
#include "ADuCM3029.h"
#include "AD5940.h"

/* Functions that used to initialize MCU platform */
uint32_t MCUPlatformInit(void *pCfg);

int main(void)
{
  void AD5940_Main(void);
  MCUPlatformInit(0);
  AD5940_MCUResourceInit(0);
  printf("Urine Output Impedance Monitor - Build Time:%s\n", __TIME__);
  AD5940_Main();
}

/* Below functions are used to initialize MCU Platform */
uint32_t MCUPlatformInit(void *pCfg)
{
  int UrtCfg(int iBaud);

  /* Stop watch dog timer (ADuCM3029) */
  pADI_WDT0->CTL = 0xC9;
  /* Clock Configure */
  pADI_CLKG0_OSC->KEY = 0xCB14;
  pADI_CLKG0_OSC->CTL =
    BITM_CLKG_OSC_CTL_HFOSCEN|BITM_CLKG_OSC_CTL_HFXTALEN;

  while((pADI_CLKG0_OSC->CTL&BITM_CLKG_OSC_CTL_HFXTALOK) == 0);

  pADI_CLKG0_OSC->KEY = 0xCB14;
  pADI_CLKG0_CLK->CTL0 = 0x201;          /* Select XTAL as system clock */
  pADI_CLKG0_CLK->CTL1 = 0;              /* ACLK,PCLK,HCLK divided by 1 */
  pADI_CLKG0_CLK->CTL5 = 0x00;           /* Enable clock to all peripherals */

  UrtCfg(230400); /* Baud rate: 230400 */
  return 1;
}

/**
	@brief Configure UART for serial output.
	@param iBaud : Baud rate (e.g. 230400)
**/
int UrtCfg(int iBaud)
{
  int iBits = 3; /* 8 bits */
  int iFormat = 0;
  int i1;
  int iDiv;
  int iRtC;
  int iOSR;
  int iPllMulValue;
  unsigned long long ullRtClk = 16000000;

  /* Setup P0[11:10] as UART pins */
  pADI_GPIO0->CFG = (1<<22)|(1<<20)|(pADI_GPIO0->CFG&(~((3<<22)|(3<<20))));

  iDiv = (pADI_CLKG0_CLK->CTL1 & BITM_CLKG_CLK_CTL1_PCLKDIVCNT);
  iDiv = iDiv >> 8;
  if(iDiv == 0) iDiv = 1;
  iRtC = (pADI_CLKG0_CLK->CTL0 & BITM_CLKG_CLK_CTL0_CLKMUX);

  switch(iRtC)
  {
  case 0: ullRtClk = 26000000; break;
  case 1:
    if((pADI_CLKG0_CLK->CTL0 & 0x200) == 0x200)
      ullRtClk = 26000000;
    else
      ullRtClk = 16000000;
    break;
  case 2:
    iPllMulValue = (pADI_CLKG0_CLK->CTL3 & BITM_CLKG_CLK_CTL3_SPLLNSEL);
    ullRtClk = (iPllMulValue * 1000000);
    break;
  case 3: ullRtClk = 26000000; break;
  default: break;
  }

  pADI_UART0->COMLCR2 = 0x3;
  iOSR = 32;
  i1 = (ullRtClk/(iOSR*iDiv))/iBaud - 1;
  pADI_UART0->COMDIV = i1;
  pADI_UART0->COMFBR = 0x8800|(((((2048/(iOSR*iDiv))*ullRtClk)/i1)/iBaud)-2048);
  pADI_UART0->COMIEN = 0;
  pADI_UART0->COMLCR = (iFormat & 0x3c) | (iBits & 3);
  pADI_UART0->COMFCR = (BITM_UART_COMFCR_RFTRIG & 0) | BITM_UART_COMFCR_FIFOEN;
  pADI_UART0->COMFCR |= BITM_UART_COMFCR_RFCLR | BITM_UART_COMFCR_TFCLR;
  pADI_UART0->COMFCR &= ~(BITM_UART_COMFCR_RFCLR | BITM_UART_COMFCR_TFCLR);

  NVIC_EnableIRQ(UART_EVT_IRQn);
  pADI_UART0->COMIEN = BITM_UART_COMIEN_ERBFI | BITM_UART_COMIEN_ELSI;
  return pADI_UART0->COMLSR;
}

#include "stdio.h"
#ifdef __ICCARM__
int putchar(int c)
#else
int fputc(int c, FILE *f)
#endif
{
  pADI_UART0->COMTX = c;
  while((pADI_UART0->COMLSR & 0x20) == 0);
  return c;
}
