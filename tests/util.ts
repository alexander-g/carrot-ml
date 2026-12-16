
export function assert_not_error<T>(x:T|Error): asserts x is T {
    if(x instanceof Error)
        throw x as Error
    
    return
}
