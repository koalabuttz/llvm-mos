; RUN: llc -verify-machineinstrs -enable-machine-outliner=always --filetype=asm < %s | FileCheck %s
target triple = "mos"

; Functions that share common sub-sequences but differ in one immediate.
; The outliner should extract the shared prefix (jsr) and shared suffix (jmp).
; CHECK-LABEL: test1:
; CHECK:       jsr OUTLINED_FUNCTION_
; CHECK:       jmp OUTLINED_FUNCTION_
; CHECK-LABEL: test2:
; CHECK:       jsr OUTLINED_FUNCTION_
; CHECK:       jmp OUTLINED_FUNCTION_
; CHECK-LABEL: test3:
; CHECK:       jsr OUTLINED_FUNCTION_
; CHECK:       jmp OUTLINED_FUNCTION_

define i16 @test1(i16 %x) #0 {
entry:
  %y = add i16 5, %x
  %z = mul i16 4, %y
  ret i16 %z
}

define i16 @test2(i16 %x) #0 {
entry:
  %y = add i16 5, %x
  %z = mul i16 4, %y
  ret i16 %z
}

define i16 @test3(i16 %x) #0 {
entry:
  %y = add i16 5, %x
  %z = mul i16 4, %y
  ret i16 %z
}

; Additional functions with a different immediate break the sequence,
; forcing the outliner to use jsr for the prefix and jmp for the suffix.
define i16 @test4(i16 %x) #0 {
entry:
  %y = add i16 5, %x
  %z = mul i16 4, %y
  %w = add i16 %z, 1
  ret i16 %w
}

define i16 @test5(i16 %x) #0 {
entry:
  %y = add i16 5, %x
  %z = mul i16 4, %y
  %w = add i16 %z, 1
  ret i16 %w
}

define i16 @test6(i16 %x) #0 {
entry:
  %y = add i16 5, %x
  %z = mul i16 4, %y
  %w = add i16 %z, 1
  ret i16 %w
}

; Verify outlined function bodies end with rts.
; CHECK: OUTLINED_FUNCTION_{{[0-9]+}}:
; CHECK:       rts
; CHECK: OUTLINED_FUNCTION_{{[0-9]+}}:
; CHECK:       rts

attributes #0 = { minsize nounwind optsize }
